"""Audited paired inference reused; compare effects, exact tuples, and online allocation."""
from pathlib import Path
import types
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import adapter as P
_stats={'np':np};P.reuse(P.WORK/'phase6/inference6.py',['paired','holm'],_stats)

def statistics():
    # Adapt names/IDs only; preserve the tested three-contrast inference kernel.
    f=pd.read_csv(P.OUT/'tables/test_query_metrics.csv');f['method']=f.condition;P.table('test_query_metrics.csv',f)
    def read(path):
        value=P.read(path)
        if Path(path).name=='test_population.json':return {**value,'primary_ids':value['duplicate_excluded_query_ids'],'all_ids':value['all_query_ids']}
        return value
    proxy=types.SimpleNamespace(OUT=P.OUT,ROOT=P.ROOT,WORK=P.WORK,I=P.I,C=P.C,SEEDS=P.SEEDS,read=read,save=P.save,paired=_stats['paired'],holm=_stats['holm'],registry=lambda:{'primaries':P.registry()['primary_contrasts']},table=lambda name,rows:P.table(name.removeprefix('tables/'),rows))
    ns={'P':proxy,'np':np,'pd':pd,'__file__':str(P.ROOT/'Phase6A_CLINC150/src/analysis.py')};P.reuse(P.ROOT/'Phase6A_CLINC150/src/analysis.py',['statistics'],ns);ns['statistics']()
    result=P.read(P.OUT/'STATISTICAL_RESULTS.json');result.update(dataset='Banking77',encoder=P.PROV['repository'],primary_population='duplicate_excluded3073',secondary_population='full3080',adapter_source_sha256=P.I.sha256(__file__),benchmark_limit='Previously used benchmark; frozen follow-up, not untouched independent confirmation');P.save(P.OUT/'STATISTICAL_RESULTS.json',result)

def diagnostics():
    rows,index,valid=P.data();position={a:i for i,a in enumerate(index)};raw=pd.read_csv(P.OUT/'tables/per_seed_metrics_diagnostics.csv');mp=np.load(P.ASSETS/'frozen_index.npy',allow_pickle=False);mini_file=P.ROOT/'Phase2_Verification/embeddings/frozen/index_embeddings.npy';mini_meta=P.read(mini_file.with_suffix('.json'));assert P.I.sha256(mini_file)==mini_meta['sha256'] and mini_meta['identity']['index_ids']==index;mini=np.load(mini_file,allow_pickle=False);sampling=[]
    P.save(P.OUT/'SAMPLING_REFERENCE_PROVENANCE.json',{'scope':'Frozen training-index representations on identical originalBanking77IDs; no outcomes used for sampling/calibration','MiniLM':{'path':str(mini_file),'sha256':mini_meta['sha256'],'metadata_sha256':P.I.sha256(mini_file.with_suffix('.json')),'dimension':384,'identity':mini_meta['identity']},'MPNet':{'path':str(P.ASSETS/'frozen_index.npy'),'sha256':P.I.sha256(P.ASSETS/'frozen_index.npy'),'dimension':768,'identity':P.read(P.ASSETS/'frozen_index.json')['identity']}})
    for seed in P.SEEDS:
        for method in ['random','lexical','vanilla']:
            _,file,a=P.tuple_source(seed,method);t=np.array([position[int(v)] for v in a.reshape(-1,6).ravel()]).reshape(-1,6);div=raw[(raw.condition==method)&(raw.seed==seed)].iloc[0]
            for encoder,D in [('MiniLM',mini),('MPNet',mp)]:
                n=np.einsum('ij,ikj->ik',D[t[:,0]],D[t[:,2:]],dtype=float);p=np.einsum('ij,ij->i',D[t[:,0]],D[t[:,1]],dtype=float)
                sampling.append({'encoder':encoder,'sampling':method,'seed':seed,'tuples':18000,'negative_cosine_mean':float(n.mean()),'positive_cosine_mean':float(p.mean()),'max_negative_cosine_mean':float(n.max(1).mean()),'normalized_intent_entropy_macro':float(div.normalized_intent_entropy_macro),'effective_intents_macro':float(div.effective_intents_macro),'covered_intents_macro':float(div.covered_intents_macro),'tuple_content_sha256':P.arrays_digest(a),'interpretation':'Exactsame tuples/labels =>diversityidenticalbyconstruction; Frozenrepresentationhardnessencoder-specific; MiniLMusescurrentP4/5tuples,notoldMixedRNG'})
    P.table('cross_encoder_sampling_diagnostics.csv',sampling)
    online=[];bins=[];resources=[];scope=[]
    for e in P.registry()['runs']:
        d=P.RUNS/e['run_id'];P.validate(e);f=pd.read_csv(d/'online_metrics.csv');f['seed']=e['seed'];f['condition']=e['condition'];online.append(f);log=P.read(d/'training_log.json');resources.append({'condition':e['condition'],'seed':e['seed'],'training_seconds':log['seconds_total'],'attempt_seconds':P.read(P.OUT/'RUN_STATUS.json')[e['run_id']]['attempt_seconds'],'updates':log['updates'],'peak_allocated_GiB':log['peak_memory_allocated_gb'],'peak_reserved_GiB':log['peak_memory_reserved_gb'],'run_bytes':sum(p.stat().st_size for p in d.iterdir() if p.is_file()),'validation_seconds':P.read(d/'validation_manifest.json')['seconds_total'],'test_seconds':P.read(d/'evaluation_manifest.json')['seconds']})
        for name,mask in [('all',np.ones(len(f),bool)),('epoch1',f.epoch==1),('epoch2',f.epoch==2),('last100',f['update']>1026)]:
            g=f[mask];n=g.anchors;mean=lambda key:float(np.average(g[key],weights=n));scope.append({'condition':e['condition'],'seed':e['seed'],'scope':name,'anchors':int(n.sum()),'pooled_hard_fraction':float((n*g.hard_probability_mass).sum()/(n*g.negative_probability_mass).sum()),'tuple_mean_hard_fraction':mean('hard_fraction_per_tuple'),'negative_mass':mean('negative_probability_mass'),'positive_probability':mean('positive_probability'),'hard_cosine_mean':mean('hard_similarity_mean'),'random_cosine_mean':mean('random_similarity_mean'),'mean_cosine_logit_gap_proxy':(mean('hard_similarity_mean')-mean('random_similarity_mean'))/.05,'scope_note':'Actualoptimizedforward; pure-sourceabsentcosines0areN/A,notmeasuredzeros. MeancosinegapnotexactsourceLSEgap;probabilitiesnotparametergradients.'})
        for b,g in f.groupby((f['update']-1)//50):
            n=g.anchors;bins.append({'condition':e['condition'],'seed':e['seed'],'bin':int(b),'update_mean':float(g['update'].mean()),'hard_fraction_pooled':float((n*g.hard_probability_mass).sum()/(n*g.negative_probability_mass).sum()),'negative_mass':float(np.average(g.negative_probability_mass,weights=n))})
    glob=[]
    for method,g in pd.concat(online).groupby('condition'):
        n=g.anchors;glob.append({'condition':method,'pooled_hard_fraction':float((n*g.hard_probability_mass).sum()/(n*g.negative_probability_mass).sum()),'tuple_mean_hard_fraction':float(np.average(g.hard_fraction_per_tuple,weights=n)),'negative_mass':float(np.average(g.negative_probability_mass,weights=n))})
    P.table('online_scopes_per_seed.csv',scope);P.table('online_50update_bins.csv',bins);P.table('training_resources.csv',resources);P.save(P.OUT/'ONLINE_GLOBAL_SUMMARY.json',glob)
    P.save(P.OUT/'RESOURCE_SUMMARY.json',{'full_fits':25,'optimizer_updates':sum(r['updates'] for r in resources),'training_loop_seconds':sum(r['training_seconds'] for r in resources),'attempt_seconds':sum(r['attempt_seconds'] for r in resources),'validation_seconds':sum(r['validation_seconds'] for r in resources),'test_seconds':sum(r['test_seconds'] for r in resources),'peak_allocated_GiB':max(r['peak_allocated_GiB'] for r in resources),'peak_reserved_GiB':max(r['peak_reserved_GiB'] for r in resources),'new_run_bytes':sum(r['run_bytes'] for r in resources),'first_full_run':P.read(P.OUT/'FIRST_FULL_RUN_BENCHMARK.json'),'smoke':P.read(P.OUT/'GPU_SMOKE.json'),'timing_scope':'Includesinstrumentation/epochwrites,notisolatedkernels;model-evaluationtimesexcludeinitialpanelpreparation/wholephasewall'})

def cross_encoder():
    current=[r for r in P.read(P.OUT/'STATISTICAL_RESULTS.json')['comparisons'] if r['scope']=='primary'];bank=P.read(P.ROOT/'Phase6_Evaluation/FINAL_STATISTICAL_RESULTS.json')['comparisons'];historic=P.read(P.ROOT/'Phase1_Audit/independent_results.json')['overlap_excluded'];rows=[]
    for r in current:
        if r['id']=='C1':old={'mean':historic['mean_diff_pp'],'lo':historic['bootstrap_ci95_pp'][0],'hi':historic['bootstrap_ci95_pp'][1],'p':historic['randomization_p'],'p_scope':'Historicalunadjustedsecondaryoverlap-exclusionresult;oldprimaryfull3080','difference':'HistoricalMiniLMLexicalTorchs+1 versusRandoms; MPNetallTorchs; sametuplesbutpolicyconfound'}
        else:
            name='C1' if r['id']=='C2' else 'C2';b=next(x for x in bank if x['comparison']==name and x['population']=='duplicate_excluded' and x['endpoint']=='correct');old={'mean':b['mean_difference'],'lo':b['ci95_unadjusted'][0],'hi':b['ci95_unadjusted'][1],'p':b['holm_adjusted_p_two_primary'],'p_scope':'MiniLMPhase6Holm2','difference':'SameexactPhase5Hard50tuples/sharedTorchs; encoder,pretraining,tokenizer,parameterization/optimizationdiffer'}
        rows.append({'contrast':r['id'],'left':r['left'],'right':r['right'],'endpoint':'testAcc1duplicate_excluded3073','MiniLM_effect_pp':old['mean'],'MiniLM_CI_low_pp':old['lo'],'MiniLM_CI_high_pp':old['hi'],'MiniLM_p':old['p'],'MiniLM_p_scope':old['p_scope'],'MPNet_effect_pp':r['mean_difference_pp'],'MPNet_CI_low_pp':r['ci95_unadjusted_pp'][0],'MPNet_CI_high_pp':r['ci95_unadjusted_pp'][1],'MPNet_Holm3_p':r['holm_adjusted_p_three_primary'],'MPNet_minus_MiniLM_effect_pp_descriptive':r['mean_difference_pp']-old['mean'],'qualification':old['difference']+'; effectdifference descriptive,nounregisteredinteractiontestorarchitecture-onlyattribution'})
    P.table('cross_encoder_effects.csv',rows)
    # Shared-seed MiniLM context exists on validation, not a newly run test control.
    p4=pd.read_csv(P.ROOT/'Phase4_Experiments/tables/per_seed_metrics_diagnostics.csv');ctx=[]
    for seed in P.SEEDS:
        h=p4[(p4.condition=='hard100_shared')&(p4.seed==seed)].iloc[0];r=p4[(p4.condition=='original_random')&(p4.seed==seed)].iloc[0];ctx.append({'encoder':'MiniLM','split':'validation1003_already_explored','seed':seed,'Lexical_shared_minus_Random_pp':100*(h.top1_acc-r.top1_acc),'scope':'SharedTorchs/P4h4samelexicaltuples,descriptivevalidationONLY,noaddedMiniLMtestevaluation'})
    P.table('minilm_shared_seed_validation_context.csv',ctx)

if __name__=='__main__':
    from evaluation import check_analysis_sources
    check_analysis_sources()
    with threadpool_limits(limits=1):statistics();diagnostics();cross_encoder()
