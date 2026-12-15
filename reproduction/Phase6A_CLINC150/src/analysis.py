"""Prespecified three-contrast inference and descriptive training/query diagnostics."""
import math
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import adapter as P

def training_diagnostics():
    P.registry();rows,index,_=P.data();labels=[r['category'] for r in rows];classes={c:i for i,c in enumerate(sorted(set(labels)))};y=np.array([classes[c] for c in labels]);F=np.load(P.OUT/'local/frozen_index.npy',allow_pickle=False);sampling=[]
    for seed in P.SEEDS:
        for arm in ['random','lexical','mixed']:
            a=np.load(P.OUT/f'tuples/{arm}_s{seed}.npz',allow_pickle=False)['tuples'];t=a.reshape(-1,6);cos=np.einsum('ij,ikj->ik',F[t[:,0]],F[t[:,2:]],dtype=float)
            counts=np.zeros((P.N,150),int);np.add.at(counts,(np.repeat(t[:,0],4),y[t[:,2:]].ravel()),1);prob=counts/8.;entropy=-(np.where(prob>0,prob*np.log(np.maximum(prob,1e-300)),0)).sum(1)
            pooled=counts.sum(0);pr=pooled/pooled.sum();h=4 if arm=='lexical' else 0 if arm=='random' else 2
            byintent=np.zeros((150,150),int);np.add.at(byintent,y,counts);cp=byintent/byintent.sum(1)[:,None];ce=-(cp*np.log(np.maximum(cp,1e-300))).sum(1)
            sampling.append({'sampling':arm,'seed':seed,'anchors':15000,'draws':120000,'negative_cosine_mean':float(cos.mean()),'max_negative_cosine_mean':float(cos.max(1).mean()),'hard_cosine_mean':float(cos[:,:h].mean()) if h else None,'random_cosine_mean':float(cos[:,h:].mean()) if h<4 else None,'hard_count_fraction':h/4,'per_anchor_entropy_mean':float(entropy.mean()),'per_anchor_normalized_entropy_mean':float(entropy.mean()/math.log(149)),'per_anchor_effective_intents_mean':float(np.exp(entropy).mean()),'pooled_negative_intents':int((pooled>0).sum()),'pooled_normalized_entropy':float(-(pr[pr>0]*np.log(pr[pr>0])).sum()/math.log(150)),'tuple_file_sha256':P.I.sha256(P.OUT/f'tuples/{arm}_s{seed}.npz')})
            sampling[-1].update(anchor_intent_normalized_entropy_mean=float(ce.mean()/math.log(149)),anchor_intent_effective_intents_mean=float(np.exp(ce).mean()),aggregation_note='Per-anchor8drawentropy and per-anchor-intent800drawentropy kept distinct; latter matches historical Phase3 aggregation but support/intents differ across datasets.')
    P.table('tables/training_sampling_diagnostics.csv',sampling)
    calibration=[]
    for dataset,root in [('Banking77',P.ROOT/'Phase5_Experiments'),('CLINC150',P.OUT)]:
        z=np.load(root/'local/calibration_logits.npy',allow_pickle=False);cal=P.read(root/'calibration.json')
        for condition,w in cal['weights'].items():
            v=z+np.log([1,w[0],w[0],w[1],w[1]]);p=np.exp(v-v.max(1,keepdims=True));p/=p.sum(1,keepdims=True);h=p[:,1:3].sum(1);mass=p[:,1:].sum(1);rho=h/mass
            calibration.append({'dataset':dataset,'condition':condition,'tuples':len(z),'positive_cosine_mean':float(z[:,0].mean()*.05),'hard_cosine_mean':float(z[:,1:3].mean()*.05),'random_cosine_mean':float(z[:,3:].mean()*.05),'source_lse_gap_mean':float((np.logaddexp.reduce(z[:,1:3],axis=1)-np.logaddexp.reduce(z[:,3:],axis=1)).mean()),'hard_fraction_tuple_mean':float(rho.mean()),'hard_fraction_pooled':float(h.sum()/mass.sum()),'negative_mass_mean':float(mass.mean()),'cov_mass_fraction':float(np.mean(mass*rho)-mass.mean()*rho.mean()),'logits_sha256':P.I.sha256(root/'local/calibration_logits.npy'),'scope':'Training-only FrozenFP32 embeddings/float64cosines, no training-mode probe; means alone do not identify calibration root.'})
    P.table('tables/calibration_dataset_diagnostics.csv',calibration)
    online=[];scopes=[];resources=[]
    for e in P.registry()['runs']:
        d=P.OUT/'runs'/e['run_id'];P.I.validate_training(d,e['config']);f=pd.read_csv(d/'online_metrics.csv');log=P.read(d/'training_log.json');allf=f.copy();allf['method']=e['condition'];allf['seed']=e['seed'];online.append(allf)
        resources.append({'method':e['condition'],'seed':e['seed'],'updates':log['updates'],'training_seconds':log['seconds_total'],'attempt_seconds':P.read(P.OUT/'RUN_STATUS.json')[e['run_id']]['attempt_seconds'],'peak_allocated_GiB':log['peak_memory_allocated_gb'],'peak_reserved_GiB':log['peak_memory_reserved_gb'],'run_bytes':sum(p.stat().st_size for p in d.rglob('*') if p.is_file())})
        for name,mask in [('all',np.ones(len(f),bool)),('epoch1',f.epoch==1),('epoch2',f.epoch==2),('first50',f['update']<=50),('last100',f['update']>1776)]:
            g=f[mask];n=g.anchors.to_numpy();w=n/n.sum();m=g.negative_probability_mass.to_numpy();rho=g.hard_fraction_per_tuple.to_numpy();mean=lambda key:float(np.sum(w*g[key].to_numpy()))
            scopes.append({'method':e['condition'],'seed':e['seed'],'scope':name,'anchors':int(n.sum()),'hard_fraction_pooled':float(np.sum(n*g.hard_probability_mass)/np.sum(n*g.negative_probability_mass)),'hard_fraction_per_tuple_mean':mean('hard_fraction_per_tuple'),'negative_mass_mean':mean('negative_probability_mass'),'positive_probability_mean':mean('positive_probability'),'hard_probability_mass_mean':mean('hard_probability_mass'),'random_probability_mass_mean':mean('random_probability_mass'),'hard_cosine_mean':mean('hard_similarity_mean'),'random_cosine_mean':mean('random_similarity_mean'),'cosine_logit_gap_proxy':float((mean('hard_similarity_mean')-mean('random_similarity_mean'))/.05),'scope_note':'Actual optimized forward; absent-source cosines stored0areN/A; mean cosine gap is not sourceLSE gap. No parameter gradient attribution.'})
    allf=pd.concat(online,ignore_index=True);P.table('tables/online_scopes_per_seed.csv',scopes);P.table('tables/training_resources.csv',resources)
    bins=[]
    for (m,s),g in allf.groupby(['method','seed']):
        for b,f in g.groupby((g['update']-1)//50):
            n=f.anchors;bins.append({'method':m,'seed':int(s),'bin':int(b),'update_mean':float(f['update'].mean()),'hard_fraction_pooled':float((n*f.hard_probability_mass).sum()/(n*f.negative_probability_mass).sum()),'negative_mass':float(np.average(f.negative_probability_mass,weights=n)),'positive_probability':float(np.average(f.positive_probability,weights=n))})
    P.table('tables/online_50update_bins.csv',bins)
    glob=[]
    for m,g in allf.groupby('method'):
        n=g.anchors;glob.append({'method':m,'pooled_hard_fraction':float((n*g.hard_probability_mass).sum()/(n*g.negative_probability_mass).sum()),'mean_tuple_fraction':float(np.average(g.hard_fraction_per_tuple,weights=n)),'mean_negative_mass':float(np.average(g.negative_probability_mass,weights=n)),'mean_positive_probability':float(np.average(g.positive_probability,weights=n))})
    P.save(P.OUT/'online_global_summary.json',glob)
    P.save(P.OUT/'resource_summary.json',{'training_runs':25,'updates_total':sum(x['updates'] for x in resources),'training_loop_seconds':sum(x['training_seconds'] for x in resources),'attempt_seconds':sum(x['attempt_seconds'] for x in resources),'peak_allocated_GiB':max(x['peak_allocated_GiB'] for x in resources),'peak_reserved_GiB':max(x['peak_reserved_GiB'] for x in resources),'run_bytes_at_analysis':sum(x['run_bytes'] for x in resources),'timing_scope':'Training loop includes instrumentation/epoch checkpoint writes; attempt includes loading/final serialization, not profiler isolated kernels.'})

def statistics():
    P.registry();f=pd.read_csv(P.OUT/'tables/test_query_metrics.csv');f=f[f.seed.notna()].copy();f.seed=f.seed.astype(int);pop=P.read(P.OUT/'test_population.json');ids=pop['primary_ids'];prim=[];seedrows=[];transitions=[];queries=[]
    specs=P.registry()['primaries']+[{'id':'D1','left':'sbcl','right':'random'}]
    for name,qs in [('duplicate_excluded',ids),('complete',pop['all_ids'])]:
        mat={(m,s):g.set_index('query_id').loc[qs] for (m,s),g in f.groupby(['method','seed'])}
        for spec in specs:
            cid,L,R=spec['id'],spec['left'],spec['right'];diff=np.stack([(mat[(L,s)].correct-mat[(R,s)].correct).to_numpy()*100 for s in P.SEEDS]);per=diff.mean(1)
            row={'id':cid,'left':L,'right':R,'population':name,'endpoint':'Acc@1','queries':len(qs),'mean_difference_pp':float(per.mean()),'paired_seed_sample_sd_pp':float(per.std(ddof=1)),'per_seed_differences_pp':dict(zip(map(str,P.SEEDS),map(float,per))),'scope':'primary' if name=='duplicate_excluded' and cid!='D1' else 'descriptive'}
            if row['scope']=='primary':row.update(P.paired(diff.mean(0)))
            prim.append(row);seedrows.extend({'contrast':cid,'population':name,'seed':s,'difference_pp':float(v)} for s,v in zip(P.SEEDS,per))
            if name!='duplicate_excluded':continue
            for seed in P.SEEDS:
                a=mat[(L,seed)];b=mat[(R,seed)];gold=a.gold.to_numpy();tf=a.tfidf_correct.to_numpy(bool);masks={'all':np.ones(len(qs),bool),'tfidf_success':tf,'tfidf_failure':~tf,**{f'intent:{l}':gold==l for l in sorted(set(gold))}}
                for subset,mask in masks.items():
                    x=a.correct.to_numpy()[mask];y=b.correct.to_numpy()[mask]
                    transitions.append({'contrast':cid,'left':L,'right':R,'seed':seed,'subset':subset,'support':int(mask.sum()),'both_correct':int(((x==1)&(y==1)).sum()),'both_wrong':int(((x==0)&(y==0)).sum()),'left_only':int(((x==1)&(y==0)).sum()),'right_only':int(((x==0)&(y==1)).sum()),'difference_pp':float(100*np.mean(x-y)),'margin_difference':float(np.mean((a.margin-b.margin).to_numpy()[mask]))})
            left=np.stack([mat[(L,s)].correct.to_numpy() for s in P.SEEDS]);right=np.stack([mat[(R,s)].correct.to_numpy() for s in P.SEEDS])
            for j,qid in enumerate(qs):queries.append({'contrast':cid,'left':L,'right':R,'query_id':qid,'gold':mat[(L,13)].loc[qid,'gold'],'left_only_seed_count':int(((left[:,j]==1)&(right[:,j]==0)).sum()),'right_only_seed_count':int(((left[:,j]==0)&(right[:,j]==1)).sum()),'both_wrong_seed_count':int(((left[:,j]==0)&(right[:,j]==0)).sum()),'mean_margin_change':float(np.mean([mat[(L,s)].loc[qid,'margin']-mat[(R,s)].loc[qid,'margin'] for s in P.SEEDS]))})
    main=[x for x in prim if x['scope']=='primary'];assert len(main)==3
    for row,p in zip(main,P.holm([x['randomization_p'] for x in main])):row['holm_adjusted_p_three_primary']=p
    P.save(P.OUT/'STATISTICAL_RESULTS.json',{'comparisons':prim,'draws_each':10000,'statistical_seed':7607,'family':'Three prespecified main-test Acc1 contrasts only','scope':'Unadjusted percentile queryCIs conditional on five fitted pairs, not training-seed-populationCI;1000sign then1000bootstrap interleaved10times; reset percontrast; all5model outcomes stay together perquery','source_sha256':P.I.sha256(__file__),'reused_statistics_sha256':P.I.sha256(P.WORK/'phase6/inference6.py')})
    P.table('tables/paired_seed_differences.csv',seedrows);tr=P.table('tables/query_intent_transitions.csv',transitions);P.table('tables/query_seed_changes.csv',queries)
    agg=[]
    for (cid,subset),g in tr.groupby(['contrast','subset']):agg.append({'contrast':cid,'subset':subset,'support':int(g.support.iloc[0]),'mean_difference_pp':float(g.difference_pp.mean()),'seed_sample_sd_pp':float(g.difference_pp.std(ddof=1)),'positive_seeds':int((g.difference_pp>0).sum()),'negative_seeds':int((g.difference_pp<0).sum()),'left_only_mean':float(g.left_only.mean()),'right_only_mean':float(g.right_only.mean())})
    P.table('tables/intent_subset_effects.csv',agg)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['training','statistics']);args=p.parse_args()
    with threadpool_limits(limits=1):{'training':training_diagnostics,'statistics':statistics}[args.stage]()
