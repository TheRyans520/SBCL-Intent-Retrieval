"""Exhaustive top20 choose4 feasibility under frozen training-decile quotas.
No fitted model, validation outcome or test data enters the intervention rule.
"""
from itertools import combinations
import time
import numpy as np
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits
import analysis_shared as A
P=A.P
from m01_sampling import fitted_lexical

COMBINATIONS=np.array(list(combinations(range(20),4)),dtype=np.int16)

def quota_code(bins):return np.power(5,np.asarray(bins,dtype=np.int64)).sum(axis=-1)

def select_alternative(base,combo_labels,combo_codes,sem,lex,base_code):
    """Baseline indices refer to original top20 order; exact fallback preserves order."""
    baseline_div=int(A.distinct(combo_labels[base]))
    possible=np.flatnonzero(combo_codes==base_code)
    diversity=A.distinct(combo_labels[COMBINATIONS[possible]])
    best=diversity.max()
    if best<=baseline_div:return np.array(base,copy=True),False
    candidates=COMBINATIONS[possible[diversity==best]]
    semantic_cost=np.abs(np.sort(sem[candidates],axis=1)-np.sort(sem[base])).sum(axis=1)
    candidates=candidates[semantic_cost==semantic_cost.min()]
    lexical_cost=np.abs(np.sort(lex[candidates],axis=1)-np.sort(lex[base])).sum(axis=1)
    return candidates[np.flatnonzero(lexical_cost==lexical_cost.min())[0]],True

def distributions(baseline,alternative):
    return {'baseline':A.describe(baseline),'alternative':A.describe(alternative),
            'mean_change':float(np.mean(alternative-baseline)),
            'wasserstein_1':float(wasserstein_distance(baseline.ravel(),alternative.ravel()))}

def main():
    start=time.perf_counter();P.registry();rows,index,valid,labels,pos,y=A.context();F=A.frozen()
    calibration=P.ROOT/'Phase3_Analysis/local/calibration_pairs.npz'
    deciles=np.quantile(np.load(calibration,allow_pickle=False)['semantic'],np.arange(.1,1,.1))
    P.save(P.OUT/'diversity_bins.json',{'definition':'Frozen cosine deciles; Phase3 fixed 200000 eligible training pairs; searchsorted side=right',
        'internal_edges':deciles.tolist(),'calibration_sha256':P.I.sha256(calibration),'registered_before_outcomes':'EXPERIMENT_PROTOCOL.md'})
    pools=P.read(P.C.CACHE/'lexical_pool.json');X,_,_=fitted_lexical(rows,index)
    tuples=[];keys=[]
    for s in P.SEEDS:
        t=np.load(P.tuples_path(s,'h4'),allow_pickle=False)['tuples']
        for e in range(2):
            t0=t[e];ordered=t0[np.argsort([pos[int(a)] for a in t0[:,0]])];assert ordered[:,0].tolist()==index
            tuples.append(ordered);keys.append((s,e))
    baseline=np.stack(tuples);alternative=baseline.copy();n=len(keys)
    bsem=np.zeros((n,9000,4));asem=np.zeros_like(bsem);blex=np.zeros_like(bsem);alex=np.zeros_like(bsem)
    bdiv=np.zeros((n,9000),dtype=np.int8);adiv=bdiv.copy();changed=np.zeros((n,9000),dtype=bool)
    for a,rowid in enumerate(index):
        pool=np.array(pools[str(rowid)]);pp=A.positions(pool,pos);pl=y[pp];sem=F[pp].astype(float)@F[a].astype(float)
        lex=(X[a]@X[pp].T).toarray().ravel();bins=np.searchsorted(deciles,sem,side='right')
        codes=quota_code(bins[COMBINATIONS]);lookup={int(r):i for i,r in enumerate(pool)}
        for k in range(n):
            base=np.array([lookup[int(r)] for r in baseline[k,a,2:]])
            chosen,change=select_alternative(base,pl,codes,sem,lex,quota_code(bins[base]))
            assert len(set(chosen))==4 and quota_code(bins[base])==quota_code(bins[chosen])
            assert np.all(pl[chosen]!=y[a])
            alternative[k,a,2:]=pool[chosen];changed[k,a]=change
            bdiv[k,a]=A.distinct(pl[base]);adiv[k,a]=A.distinct(pl[chosen])
            bsem[k,a]=sem[base];asem[k,a]=sem[chosen];blex[k,a]=lex[base];alex[k,a]=lex[chosen]
            if not change:assert np.array_equal(alternative[k,a],baseline[k,a])
        if (a+1)%1000==0:print(f'Diversity exhaustive search {a+1}/9000 anchors',flush=True)
    assert np.all(adiv>=bdiv) and np.array_equal(changed,adiv>bdiv)
    assert np.array_equal(alternative[:,:,:2],baseline[:,:,:2])
    np.savez_compressed(P.OUT/'local/diversity_feasibility.npz',baseline=baseline,alternative=alternative,seeds=np.array([s for s,e in keys]),epochs=np.array([e for s,e in keys]),changed=changed,baseline_diversity=bdiv,alternative_diversity=adiv)
    metrics={}
    for scope,mask in [('all',np.ones(changed.shape,dtype=bool)),('changed',changed)]:
        metrics[scope]={'tuples':int(mask.sum()),'semantic':distributions(bsem[mask].ravel(),asem[mask].ravel()),'lexical':distributions(blex[mask].ravel(),alex[mask].ravel())}
    continuous=all(abs(metrics[scope]['semantic']['mean_change'])<=.005 and metrics[scope]['semantic']['wasserstein_1']<=.005 and abs(metrics[scope]['lexical']['mean_change'])<=.005 and metrics[scope]['lexical']['wasserstein_1']<=.01 for scope in ['all','changed'])
    report={'status':'feasibility_only_no_training','tuples':int(changed.size),'anchors':9000,'seeds':P.SEEDS,'epochs':2,
        'feasible_intervention_rate':float(changed.mean()),'fallback_rate':float((~changed).mean()),
        'baseline_distinct_intents_mean':float(bdiv.mean()),'alternative_distinct_intents_mean':float(adiv.mean()),'mean_distinct_intent_gain':float((adiv-bdiv).mean()),
        'baseline_repeated_intent_tuple_fraction':float((bdiv<4).mean()),'alternative_repeated_intent_tuple_fraction':float((adiv<4).mean()),
        'exact_bin_counts_all_match':True,'infeasible_fallback_exact':True,'continuous_tolerances_pass_both_scopes':continuous,
        'distribution_comparisons':metrics,'seconds_total':time.perf_counter()-start,'candidate_combinations_per_anchor':len(COMBINATIONS),
        'source_sha256':P.I.sha256(__file__),'interpretation':'Decile counts are exact; continuous matching requires both prespecified scope tolerances. No downstream retrieval effect is measured.'}
    intentrows=[]
    for c,label in enumerate(labels):
        take=y==c;intentrows.append({'intent':label,'anchors':int(take.sum()),'tuples':int(n*take.sum()),'interventions':int(changed[:,take].sum()),'feasible_rate':float(changed[:,take].mean()),'fallback_rate':float((~changed[:,take]).mean()),'mean_label_gain':float((adiv[:,take]-bdiv[:,take]).mean()),'baseline_distinct':float(bdiv[:,take].mean()),'alternative_distinct':float(adiv[:,take].mean())})
    A.table('diversity_feasibility_by_intent.csv',intentrows)
    A.table('diversity_feasibility_by_seed_epoch.csv',[{'seed':s,'epoch':e+1,'feasible_rate':float(changed[k].mean()),'label_gain':float((adiv[k]-bdiv[k]).mean()),'baseline_repeated':float((bdiv[k]<4).mean()),'alternative_repeated':float((adiv[k]<4).mean())} for k,(s,e) in enumerate(keys)])
    A.table('diversity_distribution_checks.csv',[{'scope':scope,'metric':kind,'baseline_mean':d['baseline']['mean'],'alternative_mean':d['alternative']['mean'],'mean_change':d['mean_change'],'wasserstein_1':d['wasserstein_1']} for scope,v in metrics.items() for kind,d in v.items() if kind!='tuples'])
    report['intent_coverage_with_at_least_one_intervention']=sum(r['interventions']>0 for r in intentrows)
    P.save(P.OUT/'diversity_feasibility.json',report);print(report,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
