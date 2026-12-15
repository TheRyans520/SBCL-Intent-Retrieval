"""Registered paired query inference; fitted seeds stay together per query."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import analysis_shared as A
P=A.P
from stats import paired_stats

CONTRASTS=[('C1','hard25','restricted_random','prespecified'),('C2','restricted_random','original_random','prespecified'),
           ('C3','hard100_shared','hard100_legacy','prespecified'),
           ('D1','hard50','restricted_random','descriptive'),('D2','hard100_shared','restricted_random','descriptive'),
           ('D3','hard100_shared','original_random','descriptive'),('D4','hard100_legacy','original_random','descriptive')]

def holm(pvalues):
    p=np.asarray(pvalues);order=np.argsort(p,kind='stable');out=np.zeros(len(p));previous=0.
    for k,j in enumerate(order):previous=max(previous,min(1.,(len(p)-k)*p[j]));out[j]=previous
    return out

def main():
    registry=P.registry();rows,index,valid=P.data();entries={(e['condition'],e['seed']):e for e in registry['runs']}
    metrics=pd.read_csv(P.OUT/'tables/per_seed_metrics_diagnostics.csv');assert len(metrics)==30
    assert metrics.groupby('condition').size().eq(5).all()
    aggregate=[]
    for condition,g in metrics.groupby('condition',sort=False):
        for name in g.select_dtypes(include='number').columns:
            if name=='seed':continue
            aggregate.append({'condition':condition,'metric':name,'mean':float(g[name].mean()),'sample_sd':float(g[name].std(ddof=1)),'n_fitted_seeds':5})
    A.table('aggregate_metrics_diagnostics.csv',aggregate)
    allquery={};panels={}
    for key,e in entries.items():
        directory=P.OUT/'runs'/e['run_id'];m=P.read(directory/'validation_manifest.json')
        for name in ['validation_queries.csv','validation_metrics.json']:
            assert P.I.sha256(directory/name)==m['artifacts'][name]
        q=pd.read_csv(directory/'validation_queries.csv').set_index('query_id').loc[valid]
        assert q.gold.tolist()==[rows[i]['category'] for i in valid]
        ranks=q.first_relevant_rank_at10.to_numpy();rr=np.divide(1.,ranks,out=np.zeros(len(ranks)),where=ranks>0)
        allquery[key]={'top1_acc':q.correct.to_numpy(dtype=float),'acc3':((ranks>0)&(ranks<=3)).astype(float),
                       'acc5':((ranks>0)&(ranks<=5)).astype(float),'mrr10':rr,'margin':q.margin.to_numpy()}
        panel=pd.read_csv(directory/'diagnostic_panel_queries.csv')
        hard=panel[panel.panel=='lexical'].set_index('query_id').loc[valid]
        allquery[key].update(hard_panel_loss=hard.loss.to_numpy(),hard_panel_margin=hard.margin.to_numpy())
    results=[];seedrows=[];transitionrows=[];queryrows=[];primary=[]
    endpoints=['top1_acc','acc3','acc5','mrr10','hard_panel_loss','hard_panel_margin','margin']
    for name,left,right,scope in CONTRASTS:
        for endpoint in endpoints:
            scale=100. if endpoint in ['top1_acc','acc3','acc5'] else 1.
            differences=np.stack([allquery[(left,s)][endpoint]-allquery[(right,s)][endpoint] for s in P.SEEDS])*scale
            perseed=differences.mean(axis=1);row={'contrast':name,'left':left,'right':right,'scope':scope,'endpoint':endpoint,
                'unit':'percentage points' if scale==100 else 'absolute','mean_difference':float(perseed.mean()),'sample_sd_paired_seed_difference':float(perseed.std(ddof=1)),
                'queries':1003,'fitted_seed_pairs':5,'inference':'conditional on fitted models; unadjusted query CI'}
            if scope=='prespecified':
                r=paired_stats(differences.mean(axis=0),np.random.default_rng(7607))
                row.update(ci95_low=r['bootstrap_ci95_pp'][0],ci95_high=r['bootstrap_ci95_pp'][1],randomization_p=r['randomization_p'])
                if endpoint=='top1_acc':primary.append(row)
            results.append(row)
            seedrows.extend({'contrast':name,'left':left,'right':right,'endpoint':endpoint,'seed':s,'difference':float(d)} for s,d in zip(P.SEEDS,perseed))
        for s in P.SEEDS:
            leftok=allquery[(left,s)]['top1_acc'].astype(bool);rightok=allquery[(right,s)]['top1_acc'].astype(bool)
            win=leftok&~rightok;loss=rightok&~leftok
            transitionrows.append({'contrast':name,'left':left,'right':right,'scope':scope,'seed':s,'wins':int(win.sum()),'losses':int(loss.sum()),
                'both_correct':int((leftok&rightok).sum()),'both_wrong':int((~leftok&~rightok).sum()),'net_gain_queries':int(win.sum()-loss.sum())})
        L=np.stack([allquery[(left,s)]['top1_acc'] for s in P.SEEDS]);R=np.stack([allquery[(right,s)]['top1_acc'] for s in P.SEEDS])
        for k,qid in enumerate(valid):
            w=int(np.sum((L[:,k]==1)&(R[:,k]==0)));l=int(np.sum((R[:,k]==1)&(L[:,k]==0)))
            queryrows.append({'contrast':name,'query_id':qid,'intent':rows[qid]['category'],'win_seed_count':w,'loss_seed_count':l,'net_paired_seed_count':w-l})
    adjusted=holm([r['randomization_p'] for r in primary])
    for row,p in zip(primary,adjusted):row['holm_adjusted_p_acc1_family3']=float(p)
    A.table('statistical_comparisons.csv',results);A.table('paired_seed_differences.csv',seedrows)
    A.table('query_win_loss_by_seed.csv',transitionrows);A.table('query_win_loss_all_ids.csv',queryrows)
    summary={'prespecified_acc1_contrasts':primary,'draws_each':10000,'seed':7607,
        'resampling':'1000 sign draws then 1000 bootstrap draws, repeated ten batches; restart RNG7607 per contrast/endpoint; all five fitted seeds retained per query',
        'multiplicity':'Holm only three prespecified Acc1 p values; other p/CI exploratory and unadjusted',
        'conditional_inference':'Query uncertainty for these fitted seed pairs; no population-of-seeds claim and no equivalence claim.',
        'source_sha256':P.I.sha256(__file__),'reused_original_stats_sha256':P.I.sha256(P.WORK/'experiment/stats.py')}
    P.save(P.OUT/'statistical_summary.json',summary);print(primary,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
