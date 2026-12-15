"""Four prespecified query-paired validation contrasts; compact actual-online evidence."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import adapter as P
_ns={'np':np};P.reuse(P.WORK/'phase6/inference6.py',['paired','holm'],_ns);paired=_ns['paired'];holm=_ns['holm']

def collect():
    r=P.registry();entries=[];rows=[];new=pd.read_csv(P.OUT/'tables/per_seed_metrics_diagnostics.csv')
    for e in r['runs']:
        entries.append({**e,'directory':str(P.OUT/'runs'/e['run_id']),'new_fit':True});row=new[(new.condition==e['condition'])&(new.seed==e['seed'])].iloc[0].to_dict();row.update(new_fit=True,source_phase='6B',run_id=e['run_id']);rows.append(row)
    for phase,select in [(5,{'sbcl':'fixed','vanilla':'vanilla'}),(4,{m:m for m in ['original_random','restricted_random','hard25']})]:
        source=P.ROOT/f'Phase{phase}_Experiments';reg=P.read(source/'EXPERIMENT_REGISTRY.json');table=pd.read_csv(source/'tables/per_seed_metrics_diagnostics.csv')
        for e in reg['runs']:
            if e['condition'] not in select:continue
            d=source/'runs'/e['run_id'];P.OldI.validate_training(d,e['config']);vm=P.read(d/'validation_manifest.json');diag=P.read(d/'diagnostics.json')
            for name in ['validation_queries.csv','validation_metrics.json']:assert P.I.sha256(d/name)==vm['artifacts'][name]
            assert P.I.sha256(d/'diagnostic_panel_queries.csv')==diag['artifacts']['diagnostic_panel_queries.csv']
            row=table[(table.condition==e['condition'])&(table.seed==e['seed'])].iloc[0].to_dict();assert abs(row['top1_acc']-vm['metrics']['top1_acc'])<1e-12 and abs(row['lexical_loss']-diag['panels']['lexical']['loss'])<1e-12
            row.update(condition=select[e['condition']],new_fit=False,source_phase=str(phase),run_id=e['run_id']);rows.append(row);entries.append({**e,'condition':select[e['condition']],'directory':str(d),'new_fit':False})
    f=P.table('all_context_per_seed_metrics.csv',rows);assert len(f)==40;agg=[]
    for condition,g in f.groupby('condition'):
        assert len(g)==5
        for metric in g.select_dtypes('number').columns:
            if metric=='seed':continue
            agg.append({'condition':condition,'metric':metric,'mean':float(g[metric].mean()),'sample_sd':float(g[metric].std(ddof=1)),'n_fitted_seeds':5,'new_fit':bool(g.new_fit.iloc[0])})
    P.table('all_context_aggregate_metrics.csv',agg);P.save(P.OUT/'REFERENCE_REGISTRY.json',{'entries':entries,'new_fullfits':15,'reused_validation_fits':25,'test_access':False})
    train,index,valid=P.data();q={};allqueries=[];panels=[]
    for e in entries:
        d=__import__('pathlib').Path(e['directory']);f=pd.read_csv(d/'validation_queries.csv').set_index('query_id').loc[valid];assert f.gold.tolist()==[train[i]['category'] for i in valid];k=f.first_relevant_rank_at10.to_numpy();f['rr10']=np.divide(1.,k,out=np.zeros(len(k),float),where=k>0);f['acc3']=((k>0)&(k<=3)).astype(int);f['acc5']=((k>0)&(k<=5)).astype(int)
        panel=pd.read_csv(d/'diagnostic_panel_queries.csv');hard=panel[panel.panel=='lexical'].set_index('query_id').loc[valid];f['hard_loss']=hard.loss;f['hard_margin']=hard.margin;q[(e['condition'],e['seed'])]=f
        out=f.reset_index();out['condition']=e['condition'];out['seed']=e['seed'];allqueries.append(out);panel['condition']=e['condition'];panel['seed']=e['seed'];panels.append(panel)
    P.table('validation_query_metrics.csv',pd.concat(allqueries));P.table('common_panel_query_metrics.csv',pd.concat(panels));return q

def inference(q):
    specs=P.registry()['primary_contrasts'];results=[];seedrows=[];trans=[];changes=[];train,index,valid=P.data();gold=np.array([train[i]['category'] for i in valid]);wrong=set(P.read(P.C.CACHE/'tfidf_val_errors.json'));tf=np.array([i not in wrong for i in valid]);masks={'all':np.ones(len(valid),bool),'tfidf_success':tf,'tfidf_failure':~tf,**{f'intent:{label}':gold==label for label in sorted(set(gold))}}
    for item in specs:
        cid,L,R=item['id'],item['left'],item['right'];delta=np.stack([(q[(L,s)].correct-q[(R,s)].correct).to_numpy()*100 for s in P.SEEDS]);per=delta.mean(1);row={'id':cid,'left':L,'right':R,'endpoint':'validationAcc1','mean_difference_pp':float(per.mean()),'paired_seed_sample_sd_pp':float(per.std(ddof=1)),'per_seed_differences_pp':dict(zip(map(str,P.SEEDS),map(float,per))),'queries':1003,**paired(delta.mean(0))};results.append(row);seedrows.extend({'contrast':cid,'seed':s,'difference_pp':float(v)} for s,v in zip(P.SEEDS,per))
        for seed in P.SEEDS:
            a=q[(L,seed)];b=q[(R,seed)]
            for name,mask in masks.items():
                x=a.correct.to_numpy()[mask];y=b.correct.to_numpy()[mask];trans.append({'contrast':cid,'left':L,'right':R,'seed':seed,'subset':name,'support':int(mask.sum()),'both_correct':int(((x==1)&(y==1)).sum()),'both_wrong':int(((x==0)&(y==0)).sum()),'left_only':int(((x==1)&(y==0)).sum()),'right_only':int(((x==0)&(y==1)).sum()),'difference_pp':float(100*np.mean(x-y)),'margin_difference':float(np.mean((a.margin-b.margin).to_numpy()[mask]))})
        a=np.stack([q[(L,s)].correct.to_numpy() for s in P.SEEDS]);b=np.stack([q[(R,s)].correct.to_numpy() for s in P.SEEDS])
        changes.extend({'contrast':cid,'query_id':int(qid),'gold':str(gold[j]),'left_only_seeds':int(((a[:,j]==1)&(b[:,j]==0)).sum()),'right_only_seeds':int(((a[:,j]==0)&(b[:,j]==1)).sum()),'both_wrong_seeds':int(((a[:,j]==0)&(b[:,j]==0)).sum())} for j,qid in enumerate(valid))
    for row,p in zip(results,holm([r['randomization_p'] for r in results])):row['holm_adjusted_p_four_primary']=p
    P.save(P.OUT/'STATISTICAL_RESULTS.json',{'comparisons':results,'primary_population':'already-exploredBanking77validation1003','draws_each':10000,'seed':7607,'resampling':'1000sign then1000bootstrap×10;5fittedpairs retainedperquery;restartpercontrast','scope':'FourAcc1Holmfamily only;unadjustedqueryCI conditionalonfits,notseed-populationCI or independentgeneralization;otheroutcomesdescriptive','source_sha256':P.I.sha256(__file__)})
    P.table('paired_seed_differences.csv',seedrows);P.table('query_intent_transitions.csv',trans);P.table('query_seed_changes.csv',changes)

def online():
    scopes=[];bins=[];hist=[];resources=[];globalrows=[]
    for condition in P.CONDITIONS:
        allf=[]
        for e in P.registry()['runs']:
            if e['condition']!=condition:continue
            d=P.OUT/'runs'/e['run_id'];P.validate(d,e['config']);f=pd.read_csv(d/'online_metrics.csv');log=P.read(d/'training_log.json');f['seed']=e['seed'];allf.append(f)
            resources.append({'condition':condition,'seed':e['seed'],'training_seconds':log['seconds_total'],'attempt_seconds':P.read(P.OUT/'RUN_STATUS.json')[e['run_id']]['attempt_seconds'],'updates':log['updates'],'peak_allocated_GiB':log['peak_memory_allocated_gb'],'peak_reserved_GiB':log['peak_memory_reserved_gb'],'run_bytes':sum(x.stat().st_size for x in d.iterdir() if x.is_file())})
            for name,take in [('all',np.ones(len(f),bool)),('epoch1',f.epoch==1),('epoch2',f.epoch==2),('last100',f['update']>1026)]:
                g=f[take];n=g.anchors;average=lambda key:float(np.average(g[key],weights=n));scopes.append({'condition':condition,'seed':e['seed'],'scope':name,'anchors':int(n.sum()),'pooled_hard_fraction':float((n*g.hard_probability_mass).sum()/(n*g.negative_probability_mass).sum()),'mean_tuple_fraction':average('hard_fraction_per_tuple'),'negative_mass':average('negative_probability_mass'),'positive_probability':average('positive_probability'),'source_lse_gap':average('source_lse_gap_mean'),'weight_hard_mean':average('weight_hard'),'weight_random_mean':average('weight_random'),'weight_hard_min':float(g.weight_hard_q000.min()),'weight_hard_max':float(g.weight_hard_q100.max()),'weight_random_min':float(g.weight_random_q000.min()),'weight_random_max':float(g.weight_random_q100.max()),**{k:float(g[k].max()) for k in ['target_deviation_max_abs','log_partition_error_max_abs','reference_negative_mass_error_max_abs','reference_forward_loss_error_max_abs']}})
            for b,g in f.groupby((f['update']-1)//50):
                n=g.anchors;bins.append({'condition':condition,'seed':e['seed'],'bin':int(b),'update_mean':float(g['update'].mean()),'hard_fraction_pooled':float((n*g.hard_probability_mass).sum()/(n*g.negative_probability_mass).sum()),'negative_mass':float(np.average(g.negative_probability_mass,weights=n)),'weight_hard_mean':float(np.average(g.weight_hard,weights=n)),'weight_random_mean':float(np.average(g.weight_random,weights=n))})
        g=pd.concat(allf);n=g.anchors;globalrows.append({'condition':condition,'pooled_hard_fraction':float((n*g.hard_probability_mass).sum()/(n*g.negative_probability_mass).sum()),'tuple_mean_hard_fraction':float(np.average(g.hard_fraction_per_tuple,weights=n)),'negative_mass':float(np.average(g.negative_probability_mass,weights=n)),'target_deviation_max_abs':float(g.target_deviation_max_abs.max()),'partition_error_max_abs':float(g.log_partition_error_max_abs.max()),'same_input_mass_error_max_abs':float(g.reference_negative_mass_error_max_abs.max()),'same_input_loss_error_max_abs':float(g.reference_forward_loss_error_max_abs.max())})
        for source in ['hard','random']:
            for k in range(66):hist.append({'condition':condition,'source':source,'bin':k,'log_lower':None if k==0 else -16+k-1,'log_upper':None if k==65 else -16+k,'count':int(g[f'logweight_{source}_bin{k:02d}'].sum()),'interpretation':'Logweight histogram counts,under/overflow explicit; no clipping. Globalquantiles onlyintervalbounds,not averaged per-updatequantiles.'})
    P.table('online_scopes_per_seed.csv',scopes);P.table('online_50update_bins.csv',bins);P.table('dynamic_weight_histograms.csv',hist);P.table('training_resources.csv',resources);P.save(P.OUT/'ONLINE_GLOBAL_SUMMARY.json',globalrows)
    P.save(P.OUT/'RESOURCE_SUMMARY.json',{'full_fits':15,'updates':sum(r['updates'] for r in resources),'training_loop_seconds':sum(r['training_seconds'] for r in resources),'attempt_seconds':sum(r['attempt_seconds'] for r in resources),'peak_allocated_GiB':max(r['peak_allocated_GiB'] for r in resources),'peak_reserved_GiB':max(r['peak_reserved_GiB'] for r in resources),'run_bytes':sum(r['run_bytes'] for r in resources),'validation_seconds':sum(P.read(P.OUT/'runs'/e['run_id']/'validation_manifest.json')['seconds_total'] for e in P.registry()['runs']),'smoke':P.read(P.OUT/'local/gpu_smoke.json'),'scope':'Loopincludesinstrumentation/epochwrites;notisolatedGPUkernels;only15newfullfits,oldreferencefitsreused'})

if __name__=='__main__':
    with threadpool_limits(limits=1):inference(collect());online()
