"""Weighted explicit InfoNCE and detached, RNG-free online diagnostics."""
import math
import torch
import phase5_shared as P

def weighted_loss(logits,weights=(1.,1.)):
    wh,wr=map(float,weights)
    if not (math.isfinite(wh) and math.isfinite(wr) and wh>0 and wr>0):raise ValueError('Weights must be finite and positive')
    labels=torch.zeros(len(logits),dtype=torch.long,device=logits.device)
    # Algebraically identity. Retain the audited CE kernel for exact Vanilla reproduction.
    if wh==wr==1.:return torch.nn.functional.cross_entropy(logits,labels)
    dtype=torch.float64 if logits.dtype==torch.float64 else torch.float32
    z=logits.to(dtype);lw=z.new_tensor([0.,math.log(wh),math.log(wh),math.log(wr),math.log(wr)])
    return (torch.logsumexp(z+lw,dim=1)-z[:,0]).mean()

class Online:
    fields=['positive_probability','negative_probability_mass','hard_probability_mass','random_probability_mass',
        'hard_fraction_per_tuple','hard_similarity_mean','random_similarity_mean','hard_similarity_max_mean','random_similarity_max_mean',
        'max_negative_probability_mean','max_hard_probability_mean','max_random_probability_mean','max_conditional_negative_share_mean',
        'positive_logit_derivative','hard_cosine_derivative_sum','random_cosine_derivative_sum']
    def __init__(self,weights):self.weights=weights;self.parts=[];self.n=0
    @torch.no_grad()
    def add(self,logits,cosines):
        wh,wr=self.weights;z=logits.detach().float();cos=cosines.detach().float()
        lw=z.new_tensor([0.,math.log(wh),math.log(wh),math.log(wr),math.log(wr)])
        p=(z+lw).softmax(dim=1);hard=p[:,1:3].sum(1);rand=p[:,3:5].sum(1);neg=hard+rand
        v=[p[:,0],neg,hard,rand,hard/neg,cos[:,1:3].mean(1),cos[:,3:5].mean(1),cos[:,1:3].max(1).values,cos[:,3:5].max(1).values,
            p[:,1:].max(1).values,p[:,1:3].max(1).values,p[:,3:].max(1).values,p[:,1:].max(1).values/neg,
            p[:,0]-1.,hard/P.C.TAU,rand/P.C.TAU]
        self.parts.append(torch.stack([x.sum() for x in v]).detach());self.n+=len(z)
    def finish(self,update,loss):
        vals=torch.stack(self.parts).sum(0).cpu().tolist();result={k:float(v/self.n) for k,v in zip(self.fields,vals)}
        result.update(update=update,epoch=(update-1)//563+1,anchors=self.n,loss=float(loss),
            hard_fraction_pooled=vals[2]/vals[1],weight_hard=self.weights[0],weight_random=self.weights[1])
        return result

def forward_loss(model,tokenizer,rows,group,device,weights,online=None):
    enc=tokenizer(P.T.microbatch_texts(rows,group),padding=True,truncation=True,max_length=P.C.MAXLEN,return_tensors='pt').to(device)
    hidden=model(**enc).last_hidden_state;mask=enc['attention_mask'].unsqueeze(-1).to(hidden.dtype)
    pooled=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1e-9);emb=torch.nn.functional.normalize(pooled,p=2,dim=1).view(len(group),6,-1)
    cosines=torch.bmm(emb[:,1:],emb[:,0].unsqueeze(2)).squeeze(2);logits=cosines/P.C.TAU
    loss=weighted_loss(logits,weights)
    if online is not None:online.add(logits,cosines)
    return loss
