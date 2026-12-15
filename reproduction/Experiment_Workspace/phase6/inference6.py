"""Prespecified conditional query statistics and descriptive robustness."""
import numpy as np
import shared6 as P
def paired(d):
    rng=np.random.default_rng(7607);observed=float(np.mean(d));boots=[];exceed=0;n=len(d)
    for _ in range(10):
        signs=rng.integers(0,2,(1000,n))*2-1
        exceed+=int((abs((signs*d).mean(1))>=abs(observed)-1e-12).sum())
        ids=rng.integers(0,n,(1000,n));boots.append(d[ids].mean(1))
    ci=np.percentile(np.concatenate(boots),[2.5,97.5])
    return {'mean_difference_pp':observed,'ci95_unadjusted_pp':ci.tolist(),'randomization_p':(1+exceed)/10001}
def holm(ps):
    order=np.argsort(ps,kind='stable');out=np.zeros(len(ps));last=0
    for k,j in enumerate(order):last=max(last,min(1.,ps[j]*(len(ps)-k)));out[j]=last
    return out.tolist()
def main():
    import pandas as pd
    P.ready();allq=pd.read_csv(P.OUT/'tables/test_query_metrics.csv');results=[];seedrows=[];transitions=[];effects=[];queryrows=[]
    subsets=P.read(P.OUT/'test_population.json');keep=set(subsets['duplicate_excluded_query_ids'])
    for population in ['duplicate_excluded','all_test']:
        q=allq[allq.query_id.isin(keep)] if population=='duplicate_excluded' else allq
        qs=sorted(q.query_id.unique());mat={(c,s):g.set_index('query_id').loc[qs] for (c,s),g in q.groupby(['method','seed'])}
        prim=[]
        for cid,left,right,scope in [('C1','sbcl','vanilla','primary' if population=='duplicate_excluded' else 'secondary'),('C2','sbcl','uniform','primary' if population=='duplicate_excluded' else 'secondary'),('D1','sbcl','original_random','descriptive'),('D2','sbcl','restricted_random','descriptive')]:
            for endpoint in ['correct','acc3','acc5','rr10']:
                factor=1 if endpoint=='rr10' else 100
                diff=np.stack([(mat[(left,s)][endpoint]-mat[(right,s)][endpoint]).to_numpy()*factor for s in P.SEEDS]);per=diff.mean(1)
                row={'comparison':cid,'left':left,'right':right,'population':population,'scope':scope,'endpoint':endpoint,'unit':'absolute' if factor==1 else 'pp',
                    'mean_difference':float(per.mean()),'paired_seed_sample_sd':float(per.std(ddof=1)),'per_seed_differences':dict(zip(map(str,P.SEEDS),map(float,per))),'queries':len(qs)}
                if cid in ['C1','C2']:
                    r=paired(diff.mean(0));row.update(ci95_unadjusted=r['ci95_unadjusted_pp'],randomization_p=r['randomization_p'])
                if scope=='primary' and endpoint=='correct':prim.append(row)
                results.append(row);seedrows.extend({'comparison':cid,'population':population,'endpoint':endpoint,'seed':s,'difference':float(v)} for s,v in zip(P.SEEDS,per))
            if population!='duplicate_excluded':continue
            for s in P.SEEDS:
                L=mat[(left,s)];R=mat[(right,s)];gold=L.gold.to_numpy();masks={'all':np.ones(len(qs),bool),'tfidf_success':L.tfidf_correct.to_numpy(dtype=bool),'tfidf_failure':~L.tfidf_correct.to_numpy(dtype=bool)}
                masks.update({f'intent:{l}':gold==l for l in sorted(set(gold))})
                for label,mask in masks.items():
                    l=L.correct.to_numpy()[mask];r=R.correct.to_numpy()[mask]
                    transitions.append({'comparison':cid,'comparator':right,'seed':s,'subset':label,'support':int(mask.sum()),'both_correct':int(((l==1)&(r==1)).sum()),'both_wrong':int(((l==0)&(r==0)).sum()),'sbcl_only':int(((l==1)&(r==0)).sum()),'comparator_only':int(((l==0)&(r==1)).sum()),'accuracy_difference_pp':float(100*np.mean(l-r)),'margin_difference':float(np.mean((L.margin-R.margin).to_numpy()[mask]))})
            for qid in qs:
                win=sum(mat[('sbcl',s)].loc[qid,'correct']==1 and mat[(right,s)].loc[qid,'correct']==0 for s in P.SEEDS)
                loss=sum(mat[(right,s)].loc[qid,'correct']==1 and mat[('sbcl',s)].loc[qid,'correct']==0 for s in P.SEEDS)
                queryrows.append({'comparison':cid,'comparator':right,'query_id':int(qid),'gold':mat[('sbcl',13)].loc[qid,'gold'],'sbcl_only_seed_count':win,'comparator_only_seed_count':loss,
                    'both_wrong_seed_count':sum(mat[('sbcl',s)].loc[qid,'correct']==mat[(right,s)].loc[qid,'correct']==0 for s in P.SEEDS),
                    'mean_margin_difference':float(np.mean([mat[('sbcl',s)].loc[qid,'margin']-mat[(right,s)].loc[qid,'margin'] for s in P.SEEDS]))})
        if prim:
            for row,p in zip(prim,holm([x['randomization_p'] for x in prim])):row['holm_adjusted_p_two_primary']=p
    tr=P.table('tables/query_intent_transitions.csv',transitions);P.table('tables/query_seed_changes.csv',queryrows);P.table('tables/paired_seed_differences.csv',seedrows)
    for (cid,subset),g in tr.groupby(['comparison','subset'],sort=False):
        effects.append({'comparison':cid,'subset':subset,'support':int(g.support.iloc[0]),'mean_effect_pp':float(g.accuracy_difference_pp.mean()),'seed_sample_sd_pp':float(g.accuracy_difference_pp.std(ddof=1)),
            'positive_seeds':int((g.accuracy_difference_pp>0).sum()),'negative_seeds':int((g.accuracy_difference_pp<0).sum()),'sbcl_only_mean':float(g.sbcl_only.mean()),'comparator_only_mean':float(g.comparator_only.mean())})
    P.table('tables/intent_subset_effects.csv',effects)
    P.save(P.OUT/'FINAL_STATISTICAL_RESULTS.json',{'comparisons':results,'primary_population':'duplicate_excluded','draws_each':10000,'seed':7607,
        'resampling':'1000 signs then1000 bootstrap interleaved ×10; all5 seed outcomes kept per query; restart seed per comparison/population/endpoint',
        'scope':'Unadjusted query percentile CIs conditional on five fitted pairs; Holm only C1/C2 main3073 Acc1; all-test/MRR/Acc3/5 secondary; Random comparisons descriptive. Not independent untouched benchmark or seed-population inference.',
        'source_sha256':P.I.sha256(__file__)})
if __name__=='__main__':main()
