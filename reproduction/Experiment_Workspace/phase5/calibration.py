"""Deterministic float64 roots on Frozen training/index Hard50 tuples only."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import phase5_shared as P

def probabilities(z,wh,wr):return softmax(z+np.log([1.,wh,wh,wr,wr]),axis=1)
def measures(z,wh,wr):
    p=probabilities(z,wh,wr);h=p[:,1:3].sum(1);r=p[:,3:5].sum(1);n=h+r
    return {'hard_fraction_pooled':float(h.sum()/n.sum()),'hard_fraction_per_tuple_mean':float(np.mean(h/n)),
        'negative_mass_mean':float(n.mean()),'positive_probability_mean':float(p[:,0].mean()),'hard_probability_mass_mean':float(h.mean()),'random_probability_mass_mean':float(r.mean())}
def solve(z):
    wh,root=brentq(lambda w:measures(z,w,2-w)['hard_fraction_pooled']-.5,1e-12,2-1e-12,xtol=1e-14,rtol=1e-14,full_output=True)
    wr=2-wh;target=measures(z,wh,wr)['negative_mass_mean']
    logc,uniformroot=brentq(lambda t:measures(z,np.exp(t),np.exp(t))['negative_mass_mean']-target,-40,40,xtol=1e-13,rtol=1e-14,full_output=True)
    c=float(np.exp(logc));sb=measures(z,wh,wr);un=measures(z,c,c)
    assert abs(sb['hard_fraction_pooled']-.5)<1e-10 and abs(un['negative_mass_mean']-target)<1e-10
    return {'weights':{'vanilla':[1.,1.],'sbcl':[float(wh),float(wr)],'uniform':[c,c]},'diagnostics':{'vanilla':measures(z,1,1),'sbcl':sb,'uniform':un},
        'hard_fraction_residual':sb['hard_fraction_pooled']-.5,'uniform_negative_mass_residual':un['negative_mass_mean']-target,
        'sbcl_root':{'converged':bool(root.converged),'iterations':root.iterations,'bracket':[1e-12,2-1e-12]},
        'uniform_logc_root':{'converged':bool(uniformroot.converged),'iterations':uniformroot.iterations,'bracket':[-40,40]}}
def calibrate():
    rows,index,valid=P.data();pos={r:k for k,r in enumerate(index)};p=P.ROOT/'Phase2_Verification/embeddings/frozen/index_embeddings.npy'
    m=P.read(p.with_suffix('.json'));assert P.I.sha256(p)==m['sha256'] and m['identity']['index_ids']==index
    assert m['labels']==[rows[i]['category'] for i in index]
    F=np.load(p,allow_pickle=False);allz=[];fingerprints=[];seed_epochs=[]
    for seed in P.SEEDS:
        entry,path,a=P.tuple_source(seed);t=np.array([pos[int(x)] for x in a.ravel()]).reshape(a.shape)
        for epoch in range(2):
            b=t[epoch];z=np.column_stack([np.einsum('ij,ij->i',F[b[:,0]],F[b[:,k]],dtype=np.float64) for k in range(1,6)])/P.C.TAU
            allz.append(z);seed_epochs.append((seed,epoch))
        fingerprints.append({'seed':seed,'path':str(path),'file_sha256':P.I.sha256(path),'content_sha256':P.arrays_digest(a)})
    z=np.concatenate(allz);assert z.shape==(90000,5) and np.isfinite(z).all()
    result=solve(z);result.update(calibration_tuples=90000,precision='FP32 normalized Frozen embeddings; float64 dot/logits/softmax/root solving',temperature=P.C.TAU,
        frozen_index_sha256=P.I.sha256(p),frozen_metadata_sha256=P.I.sha256(p.with_suffix('.json')),tuple_fingerprints=fingerprints,
        train_sha256=P.I.sha256(P.C.TRAIN_CSV),split_sha256=P.I.sha256(P.C.CACHE/'split.json'),source_sha256=P.I.sha256(__file__),
        procedure='Training/index only; five seeds × two epochs equally pooled; positive included in denominator; no validation/test inputs')
    P.I.atomic_npy(P.OUT/'local/calibration_logits.npy',z);result['logits_sha256']=P.I.sha256(P.OUT/'local/calibration_logits.npy')
    result['by_seed_epoch']=[{'seed':s,'epoch':e+1,'condition':c,**measures(v,*w)} for (s,e),v in zip(seed_epochs,allz) for c,w in result['weights'].items()]
    P.save(P.OUT/'calibration.json',result);return result

if __name__=='__main__':
    P.OUT.mkdir(exist_ok=True);(P.OUT/'local').mkdir(exist_ok=True)
    with threadpool_limits(limits=1):print(calibrate())
