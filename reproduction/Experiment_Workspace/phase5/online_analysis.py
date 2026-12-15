"""Anchor-weighted summaries of actual per-update training signals, no extra forwards."""
import numpy as np
import pandas as pd
import analysis_shared as A
P=A.P

def summarize(g):
    w=g.anchors.to_numpy();out={name:float(np.average(g[name],weights=w)) for name in g.select_dtypes(include='number').columns if name not in ['update','epoch','anchors']}
    out['hard_fraction_pooled']=float(np.sum(w*g.hard_probability_mass)/np.sum(w*g.negative_probability_mass));out['anchors']=int(w.sum());out['updates']=len(g)
    return out

def main():
    summaries=[];bins=[];r=P.registry()
    for e in r['runs']:
        directory=P.OUT/'runs'/e['run_id'];g=pd.read_csv(directory/'online_metrics.csv');manifest=P.I.validate_training(directory,e['config'])
        assert P.I.sha256(directory/'online_metrics.csv')==manifest['artifacts']['online_metrics.csv']
        assert len(g)==1126 and g['update'].tolist()==list(range(1,1127)) and int(g.anchors.sum())==18000
        assert np.allclose(g.positive_probability+g.negative_probability_mass,1,atol=2e-6)
        assert np.allclose(g.hard_probability_mass+g.random_probability_mass,g.negative_probability_mass,atol=2e-6)
        assert np.allclose(g.hard_fraction_pooled,g.hard_probability_mass/g.negative_probability_mass,atol=2e-6)
        assert np.allclose(g.hard_cosine_derivative_sum,g.hard_probability_mass/.05,atol=2e-5)
        assert g.weight_hard.nunique()==g.weight_random.nunique()==1
        assert np.allclose(g.weight_hard,e['config']['loss_config']['weights'][0],rtol=1e-12,atol=1e-15)
        assert np.allclose(g.weight_random,e['config']['loss_config']['weights'][1],rtol=1e-12,atol=1e-15)
        assert np.all(g.max_negative_probability_mean<=g.negative_probability_mass+2e-6)
        for scope,take in [('all',np.ones(len(g),bool)),('epoch1',g.epoch==1),('epoch2',g.epoch==2),('last100',g['update']>1026)]:
            summaries.append({'condition':e['condition'],'seed':e['seed'],'scope':scope,**summarize(g[take])})
        for k,t in g.groupby((g['update']-1)//50):
            bins.append({'condition':e['condition'],'seed':e['seed'],'bin':int(k),'update_start':int(t['update'].min()),'update_end':int(t['update'].max()),
                'update_center':float(t['update'].mean()),**summarize(t)})
    A.table('online_summary_per_seed.csv',summaries);A.table('online_50update_bins_per_seed.csv',bins)
    summary=pd.DataFrame(summaries);aggregate=[]
    for (c,scope),g in summary.groupby(['condition','scope'],sort=False):
        for name in g.select_dtypes(include='number').columns:
            if name=='seed':continue
            aggregate.append({'condition':c,'scope':scope,'metric':name,'mean':float(g[name].mean()),'sample_sd':float(g[name].std(ddof=1))})
    A.table('online_aggregate.csv',aggregate)
    globalrows=[]
    for (c,scope),g in summary.groupby(['condition','scope'],sort=False):
        w=g.anchors.to_numpy();neg=float(np.sum(w*g.negative_probability_mass));hard=float(np.sum(w*g.hard_probability_mass))
        globalrows.append({'condition':c,'scope':scope,'anchors':int(w.sum()),'pooled_hard_fraction_all5seeds':hard/neg,
            'mean_negative_mass_all5seeds':neg/w.sum(),'mean_hard_mass_all5seeds':hard/w.sum(),
            'mean_per_tuple_hard_fraction_all5seeds':float(np.average(g.hard_fraction_per_tuple,weights=w))})
    A.table('online_global_mass_by_condition_scope.csv',globalrows)
    P.save(P.OUT/'online_analysis_manifest.json',{'rows_per_model':1126,'aggregation':'actual-anchor weighted; pooled ratios are ratios of summed source masses, never means of update ratios',
        'figure_intervals':'nonoverlapping50-update bins, final bin26; five per-seed trajectories and sampleSD; not independent timepoint inference',
        'scope':'Actual optimized dropout/BF16 forwards; detached analytical logit/cosine derivative summaries, not observed source model-parameter gradient contributions',
        'seed_aggregation':'online_aggregate reports means/SD of five per-model statistics; online_global_mass_by_condition_scope additionally pools masses across all five seeds before division.',
        'source_sha256':P.I.sha256(__file__)})
    context=pd.read_csv(P.P4/'tables/per_seed_metrics_diagnostics.csv')
    context=context[context.condition.isin(['original_random','restricted_random','hard25','hard100_shared'])].copy();context['scope']='Phase4 contextual reference, not newly fitted/direct loss comparison'
    A.table('contextual_reference_metrics.csv',context)

if __name__=='__main__':main()
