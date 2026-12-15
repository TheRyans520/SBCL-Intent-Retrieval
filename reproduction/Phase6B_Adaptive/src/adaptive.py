"""Per-tuple detached log-domain reweighting; no clipping or extra model forwards."""
import math
import numpy as np
import torch
import adapter as P
LOG_EDGES=np.arange(-16.,49.,1.)

def log_weights(logits,config):
    z=logits.detach().float();h=torch.logsumexp(z[:,1:3],1);r=torch.logsumexp(z[:,3:5],1)
    b=torch.logaddexp(h+math.log(P.REF[0]),r+math.log(P.REF[1]))
    if config['kind']=='dynamic_uniform':a=b-torch.logaddexp(h,r);c=a
    else:
        rho=config['rho'];assert 0<rho<1
        a=math.log(rho)+b-h;c=math.log1p(-rho)+b-r
    result=torch.stack([torch.zeros_like(a),a,a,c,c],1)
    if not torch.isfinite(result).all():raise FloatingPointError('Nonfinite adaptive log weights; no clipping applied')
    return result

def weighted_loss(logits,config):
    z=logits.float();lw=log_weights(z,config)
    return (torch.logsumexp(z+lw,1)-z[:,0]).mean()

class Online(P.BaseOnline):
    def __init__(self,config):
        super().__init__(P.REF);self.config=config;self.logs=[];self.extra=[]
    @torch.no_grad()
    def add(self,logits,cosines):
        z=logits.detach().float();cos=cosines.detach().float();lw=log_weights(z,self.config);p=(z+lw).softmax(1)
        hard=p[:,1:3].sum(1);rand=p[:,3:].sum(1);neg=hard+rand;frac=hard/neg
        logh=torch.logsumexp(z[:,1:3],1);logr=torch.logsumexp(z[:,3:],1);logb=torch.logaddexp(logh+math.log(P.REF[0]),logr+math.log(P.REF[1]))
        reference=z+z.new_tensor([0.,math.log(P.REF[0]),math.log(P.REF[0]),math.log(P.REF[1]),math.log(P.REF[1])]);refp=reference.softmax(1)
        target=torch.sigmoid(logh-logr) if self.config['kind']=='dynamic_uniform' else torch.full_like(frac,self.config['rho'])
        values=[p[:,0],neg,hard,rand,frac,cos[:,1:3].mean(1),cos[:,3:].mean(1),cos[:,1:3].max(1).values,cos[:,3:].max(1).values,p[:,1:].max(1).values,p[:,1:3].max(1).values,p[:,3:].max(1).values,p[:,1:].max(1).values/neg,p[:,0]-1.,hard/P.C.TAU,rand/P.C.TAU]
        self.parts.append(torch.stack([x.sum() for x in values]).detach());self.n+=len(z);self.logs.append(lw[:,[1,3]].detach())
        logpart=torch.logsumexp((z+lw)[:,1:],1)
        self.extra.append(torch.stack([frac-target,logpart-logb,neg-refp[:,1:].sum(1),torch.logsumexp(z+lw,1)-torch.logsumexp(reference,1),logh-logr,z[:,0],z[:,1:3].mean(1),z[:,3:].mean(1)],1).detach())
    def finish(self,update,loss):
        record=super().finish(update,loss);logs=torch.cat(self.logs).cpu().numpy().astype(float);e=torch.cat(self.extra).cpu().numpy().astype(float)
        for k,name in enumerate(['target_deviation','log_partition_error','reference_negative_mass_error','reference_forward_loss_error']):record[name+'_max_abs']=float(abs(e[:,k]).max())
        record.update(source_lse_gap_mean=float(e[:,4].mean()),source_lse_gap_min=float(e[:,4].min()),source_lse_gap_max=float(e[:,4].max()),positive_logit_mean=float(e[:,5].mean()),hard_logit_mean=float(e[:,6].mean()),random_logit_mean=float(e[:,7].mean()),reference_weight_hard=P.REF[0],reference_weight_random=P.REF[1])
        for j,label in enumerate(['hard','random']):
            values=np.exp(logs[:,j]);record['weight_'+label]=float(values.mean())
            for q in [0,5,50,95,100]:record[f'weight_{label}_q{q:03d}']=float(np.percentile(values,q));record[f'logweight_{label}_q{q:03d}']=float(np.percentile(logs[:,j],q))
            count=np.histogram(logs[:,j],LOG_EDGES)[0];full=[int((logs[:,j]<LOG_EDGES[0]).sum()),*map(int,count),int((logs[:,j]>LOG_EDGES[-1]).sum())];assert sum(full)==self.n
            record.update({f'logweight_{label}_bin{k:02d}':v for k,v in enumerate(full)})
        record['weight_sum_mean']=float(np.exp(logs).sum(1).mean())
        if not all(math.isfinite(v) for v in record.values()):raise FloatingPointError('Nonfinite dynamic diagnostic; no clipping applied')
        return record
