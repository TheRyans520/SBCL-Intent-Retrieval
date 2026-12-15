"""60-run provenance registry and explicitly split-labelled unified result table."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import shared6 as P

def main():
    P.ready();history=P.ROOT/'Original_Artifacts/COMP7607_Experiment_LaTeX/experiment';runs=[];rows=[]
    for arm in ['random','lexical','mixed']:
        for seed in P.SEEDS:
            d=history/'runs'/f'{arm}_s{seed}';log=P.read(d/'training_log.json');assert log['updates']==len(log['losses'])==1126 and np.isfinite(log['losses']).all()
            runs.append({'run_id':f'HIST_{arm}_s{seed}','study':'I','phase':'historical','method':arm,'seed':seed,'checkpoint':str(d/'final.pt'),'checkpoint_sha256':P.I.sha256(d/'final.pt'),
                'completion_evidence':'Existing historical audits + actual finite1126-update log/final checkpoint; historical environment/init chronology incomplete','training_log_sha256':P.I.sha256(d/'training_log.json'),
                'loss':'original unweighted explicit InfoNCE','sampling':arm,'repeated_control':False,'phase6_new_test_evaluated':False})
    for phase,study in [(4,'III'),(5,'IV')]:
        r=P.read(P.ROOT/f'Phase{phase}_Experiments/EXPERIMENT_REGISTRY.json')
        for e in r['runs']:
            d=P.ROOT/f'Phase{phase}_Experiments/runs'/e['run_id'];m=P.I.validate_training(d,e['config'])
            repeated=phase==5 and e['condition']=='vanilla' or phase==4 and e['condition'] in ['original_random','hard100_legacy']
            runs.append({'run_id':e['run_id'],'study':study,'phase':phase,'method':e['condition'],'seed':e['seed'],'checkpoint':str(d/'final.pt'),'checkpoint_sha256':m['artifacts']['final.pt'],
                'completion_evidence':'config/code/environment/finite losses/atomic checkpoint/evaluation manifests','config':e['config'],'config_fingerprint':e['config_fingerprint'],
                'loss':e['config'].get('loss_config',{'formula':'original explicit InfoNCE','weights':[1,1]}),'sampling':'Phase4 Hard50 exact fixed tuples' if phase==5 else e['config']['sampling_policy'],
                'repeated_control':repeated,'bitwise_reproduction_parent':e.get('phase4_hard50_run_id') if phase==5 and e['condition']=='vanilla' else None,
                'phase6_new_test_evaluated':phase==5 or e['condition'] in ['original_random','restricted_random']})
    assert len(runs)==60 and len({x['run_id'] for x in runs})==60
    P.save(P.OUT/'UNIFIED_TRAINING_REGISTRY.json',{'full_training_runs':60,'by_study':{'I':15,'II':0,'III':30,'IV':15},'runs':runs,
        'not_fitted_seed_replicates':['TFIDF','Frozen MiniLM','RRF(k60)'],'known_bitwise_repeated_vanilla_controls':5,
        'interpretation':'60 full fits include repeated controls; not60 novel conditions. StudyII reuses encoders and fits no models. Historical and newly evaluated models remain distinct cohorts.'})
    P.save(P.OUT/'UNIFIED_EXPERIMENT_REGISTRY.json',{'inventory_type':'Post-evaluation scientific inventory, not replacement of the immutable pre-test registry',
        'full_training_runs':60,'by_study':{'I':15,'II':0,'III':30,'IV':15},'training_runs':runs,
        'frozen_final_evaluations':[{**e,'manifest_sha256':P.I.sha256(P.OUT/'runs'/e['evaluation_id']/'evaluation_manifest.json')} for e in P.registry()['evaluations']],
        'counting_rule':'Repeated Vanilla controls are new full executions but not independent novel conditions; five exact Phase4 Hard50 tensor replays. Frozen/TFIDF/RRF are not fitted seed replicas.'})
    verified=P.read(P.ROOT/'Phase1_Audit/verified_metrics.json');panel=pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m03_common_validation_summary.csv')
    for split,values in verified.items():
        for method in ['tfidf','frozen','rrf_k60','random','lexical','mixed']:
            names=[f'{method}_s{s}' for s in P.SEEDS] if method in ['random','lexical','mixed'] else [method]
            vals=[values[n] for n in names];row={'study':'I','cohort':'historical','method':method,'dataset_split':f'{split}_all_'+('1003' if split=='val' else '3080'),
                'sampling_definition':method if len(names)==5 else 'no neural fitting','loss_definition':'unweighted explicit InfoNCE' if len(names)==5 else 'not applicable','n_seeds':5 if len(names)==5 else 0,'n_models':len(names),
                'statistical_status':'Historical prespecified Lexical−Random all-test contrast; see Phase1_Audit/independent_results.json','repeated_control':False,'provenance':'Phase1_Audit/verified_metrics.json'}
            for m,key in [('acc1','top1_acc'),('acc3','acc3'),('acc5','acc5'),('mrr10','mrr10')]:
                a=np.array([v[key] for v in vals]);row[m+'_mean']=float(a.mean());row[m+'_sample_sd']=float(a.std(ddof=1)) if len(a)>1 else None
            if split=='val' and method not in ['tfidf','rrf_k60']:
                g=panel[(panel.system.isin(names))&(panel.panel=='lexical')];row.update(hard_panel_loss=float(g.loss.mean()),hard_panel_margin=float(g.positive_negative_margin.mean()))
            rows.append(row)
    for phase,study in [(4,'III'),(5,'IV')]:
        f=pd.read_csv(P.ROOT/f'Phase{phase}_Experiments/tables/per_seed_metrics_diagnostics.csv')
        for c,g in f.groupby('condition',sort=False):
            row={'study':study,'cohort':f'Phase{phase}','method':c,'dataset_split':'validation_all_1003','sampling_definition':'fixed Phase4 Hard50' if phase==5 else c,
                'loss_definition':json.dumps(P.read(P.ROOT/'Phase5_Experiments/calibration.json')['weights'][c]) if phase==5 else 'unweighted explicit InfoNCE','n_seeds':5,
                'statistical_status':'Phase4 main3 Acc1 Holm: none significant' if phase==4 else 'Phase5 C1/C2 Acc1 Holm significant; explored validation',
                'repeated_control':phase==5 and c=='vanilla' or phase==4 and c in ['original_random','hard100_legacy'],'provenance':f'Phase{phase}_Experiments/tables/per_seed_metrics_diagnostics.csv',
                'hard_panel_loss':float(g.lexical_loss.mean()),'hard_panel_margin':float(g.lexical_positive_negative_margin.mean()),'full_index_margin':float(g.margin_mean.mean())}
            for m,key in [('acc1','top1_acc'),('acc3','acc3'),('acc5','acc5'),('mrr10','mrr10')]:row[m+'_mean']=float(g[key].mean());row[m+'_sample_sd']=float(g[key].std(ddof=1))
            rows.append(row)
    f=pd.read_csv(P.OUT/'tables/test_metrics_per_seed.csv')
    for (c,pop),g in f.groupby(['method','population'],sort=False):
        phase=4 if c in ['original_random','restricted_random'] else 5
        row={'study':'IV-final-followup','cohort':f'Phase{phase} frozen checkpoint','method':c,'dataset_split':f'test_{pop}_{int(g.queries.iloc[0])}',
            'sampling_definition':c if phase==4 else 'fixed Phase4 Hard50','loss_definition':'unweighted explicit InfoNCE' if phase==4 else json.dumps(P.read(P.ROOT/'Phase5_Experiments/calibration.json')['weights'][c]),
            'n_seeds':5,'statistical_status':'C1/C2 main3073 Acc1 Holm; other comparisons secondary/descriptive','repeated_control':c=='vanilla',
            'provenance':'Phase6_Evaluation/tables/test_metrics_per_seed.csv + frozen checkpoint/evaluation manifests','hard_panel_loss':float(g.lexical_panel_loss.mean()),'hard_panel_margin':float(g.lexical_panel_margin.mean()),'full_index_margin':float(g.retrieval_margin_mean.mean())}
        for m in ['acc1','acc3','acc5','mrr10','macro_intent_accuracy']:row[m+'_mean']=float(g[m].mean());row[m+'_sample_sd']=float(g[m].std(ddof=1))
        rows.append(row)
    P.table('FINAL_RESULTS_TABLE.csv',rows)
    P.save(P.OUT/'unified_results_manifest.json',{'rows':len(rows),'training_runs':60,'split_labelling':'Every row explicitly names population/split/cohort. Original historical test uses3080; Phase6 main3073 and full3080 distinct.',
        'missing':'Blank SD for deterministic one-system baselines, not zero/repeated five times; blank unmeasured original test panel/macro fields are unavailable, not invented.',
        'source_sha256':P.I.sha256(__file__)})
if __name__=='__main__':main()
