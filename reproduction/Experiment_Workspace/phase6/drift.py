"""Training-only forward probes and existing-log analysis. NO optimizer/backward/update."""
import math
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import shared6 as P
import train as T

def summarize(z,w):
    p=P.weighted(z,w);h=p[:,1:3].sum(1);r=p[:,3:].sum(1);m=h+r;rho=h/m
    gap=np.logaddexp.reduce(z[:,1:3],axis=1)-np.logaddexp.reduce(z[:,3:],axis=1)
    predicted=1/(1+np.exp(-(math.log(w[0]/w[1])+gap)))
    assert np.allclose(predicted,rho,atol=1e-12)
    return {'positive_probability':float(p[:,0].mean()),'negative_mass':float(m.mean()),'hard_mass':float(h.mean()),
        'hard_fraction_tuple':float(rho.mean()),'hard_fraction_pooled':float(h.sum()/m.sum()),
        'cov_negative_mass_source_fraction':float(np.mean(m*rho)-m.mean()*rho.mean()),
        'hard_cosine_mean':float(z[:,1:3].mean()*.05),'random_cosine_mean':float(z[:,3:].mean()*.05),
        'mean_individual_logit_gap':float(z[:,1:3].mean()-z[:,3:].mean()),'exact_source_LSE_gap_mean':float(gap.mean())}

def logits(model,tok,rows,group,bf16,instrument=False):
    values=[]
    for start in range(0,len(group),4):
        part=group[start:start+4];enc=tok(T.microbatch_texts(rows,part),padding=True,truncation=True,max_length=64,return_tensors='pt').to('cuda')
        # Grad-enabled forward matches training's backend; never backward or optimizer.
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
            hidden=model(**enc).last_hidden_state;mask=enc['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            pooled=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1e-9);emb=torch.nn.functional.normalize(pooled,p=2,dim=1).view(len(part),6,-1)
            z=torch.bmm(emb[:,1:],emb[:,0].unsqueeze(2)).squeeze(2)/.05
        if instrument:
            with torch.no_grad():_=(z.detach().float().softmax(1)).sum(0)
        values.append(z.detach().float().cpu().numpy());del hidden,emb,z
    return np.concatenate(values).astype(float)

def main():
    P.registry();r=P.read(P.ROOT/'Phase5_Experiments/EXPERIMENT_REGISTRY.json');cal=P.read(P.ROOT/'Phase5_Experiments/calibration.json');rows,index,valid=P.train_data();pos={i:k for k,i in enumerate(index)}
    F=np.load(P.ROOT/'Phase2_Verification/embeddings/frozen/index_embeddings.npy',allow_pickle=False);snapshots=[];trajectory=[];scope=[];probes=[]
    model,tok=P.C.load_base_model('cuda');initial=P.state_digest(model.state_dict());assert initial==r['initial_model_state_sha256']
    replay_exact=[]
    for seed in P.SEEDS:
        e=next(e for e in r['runs'] if e['condition']=='sbcl' and e['seed']==seed);a=np.load(e['config']['tuple_file'],allow_pickle=False)['tuples']
        group=[(int(t[0]),int(t[1]),list(map(int,t[2:]))) for t in a[0,:16]]
        t=np.array([[pos[int(v)] for v in row] for row in a[0,:16]])
        frozen=np.column_stack([np.einsum('ij,ij->i',F[t[:,0]],F[t[:,k]],dtype=float) for k in range(1,6)])/.05
        modes={'cached_frozen_same16':frozen}
        for mode,bf,train in [('eval_FP32',False,False),('eval_BF16',True,False),('initial_train_BF16_dropout',True,True)]:
            model.train(train);torch.manual_seed(seed);modes[mode]=logits(model,tok,rows,group,bf)
        cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state().clone()
        torch.manual_seed(seed);model.train();replay=logits(model,tok,rows,group,True,True)
        assert np.array_equal(replay,modes['initial_train_BF16_dropout']) and torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
        for c,w in cal['weights'].items():
            for mode,z in modes.items():probes.append({'seed':seed,'condition':c,'mode':mode,'anchors':16,**summarize(z,w)})
            entry=next(x for x in r['runs'] if x['condition']==c and x['seed']==seed);online=pd.read_csv(P.ROOT/'Phase5_Experiments/runs'/entry['run_id']/'online_metrics.csv').iloc[0]
            expected=summarize(modes['initial_train_BF16_dropout'],w)
            differences=[abs(expected[a]-float(online[b])) for a,b in [('negative_mass','negative_probability_mass'),('positive_probability','positive_probability'),('hard_mass','hard_probability_mass'),('hard_fraction_tuple','hard_fraction_per_tuple'),('hard_fraction_pooled','hard_fraction_pooled')]]
            replay_exact.append({'seed':seed,'condition':c,'max_probability_replay_difference':float(max(differences)),'within_2e_6':bool(max(differences)<2e-6)})
    assert P.state_digest(model.state_dict())==initial;del model;torch.cuda.empty_cache()
    for e in r['runs']:
        directory=P.ROOT/'Phase5_Experiments/runs'/e['run_id'];w=e['config']['loss_config']['weights'];g=pd.read_csv(directory/'online_metrics.csv')
        for row in g.to_dict('records'):
            trajectory.append({'condition':e['condition'],'seed':e['seed'],**row,'mean_individual_logit_gap_proxy':(row['hard_similarity_mean']-row['random_similarity_mean'])/.05})
        for label,sub in [('all',g),('epoch1',g[g.epoch==1]),('epoch2',g[g.epoch==2]),('first50',g.iloc[:50]),('last100',g.iloc[-100:])]:
            mean=lambda x:float(np.average(sub[x],weights=sub.anchors));m=mean('negative_probability_mass');h=mean('hard_probability_mass');rho=mean('hard_fraction_per_tuple')
            scope.append({'condition':e['condition'],'seed':e['seed'],'scope':label,'negative_mass':m,'positive_probability':mean('positive_probability'),
                'hard_fraction_tuple':rho,'hard_fraction_pooled':h/m,'cov_mass_fraction':h-m*rho,'hard_cosine':mean('hard_similarity_mean'),'random_cosine':mean('random_similarity_mean'),
                'mean_individual_logit_gap_proxy':(mean('hard_similarity_mean')-mean('random_similarity_mean'))/.05})
        raw=np.load(e['config']['tuple_file'],allow_pickle=False)['tuples'].reshape(-1,6);t=np.array([pos[int(i)] for i in raw.ravel()]).reshape(-1,6)
        dfile=directory/'index_embeddings.npy';meta=P.read(dfile.with_suffix('.json'));assert P.I.sha256(dfile)==meta['sha256'];D=np.load(dfile,allow_pickle=False)
        for label,enc in [('frozen',F),('final_eval',D)]:
            zs=[]
            for first in range(0,len(t),2048):
                b=t[first:first+2048];zs.append(np.column_stack([np.einsum('ij,ij->i',enc[b[:,0]],enc[b[:,k]],dtype=float) for k in range(1,6)])/.05)
            snapshots.append({'condition':e['condition'],'seed':e['seed'],'snapshot':label,**summarize(np.concatenate(zs),w)})
    P.table('tables/drift_initial_modes.csv',probes);P.table('tables/drift_first_update_replay.csv',replay_exact);P.table('tables/drift_online_trajectory.csv',trajectory);P.table('tables/drift_online_scopes.csv',scope);P.table('tables/drift_exact_snapshots.csv',snapshots)
    P.save(P.OUT/'drift_manifest.json',{'no_parameter_updates':True,'initial_model_digest_unchanged':initial,'initial_forward_logging_rng_invariant':True,
        'first_update_probability_replay_matches_2e_6':all(x['within_2e_6'] for x in replay_exact),'model_updates_or_backwards':0,
        'limits':'First16 anchors per seed only for paired mode probes. No intermediate epoch model weights/full per-tuple online logits saved; online LSE gaps cannot be reconstructed from mean cosines. Fixed-embedding snapshots and actual-log proxies distinguished. No performance causation or parameter-gradient attribution.',
        'source_sha256':P.I.sha256(__file__)})
    print('Drift analysis complete: no optimizer/backward/parameter updates.',flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main()
