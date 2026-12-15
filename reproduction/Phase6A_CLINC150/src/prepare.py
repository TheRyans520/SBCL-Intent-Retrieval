"""Official-split ingestion, train-only caches/calibration and pre-outcome freeze."""
import csv,json,random,shutil,time
from collections import Counter,defaultdict
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import adapter as P

RULES='Retain all15000 official training examples (no normalized within-train duplicates); exclude OOS. Positives must differ in normalized text; negatives must differ in intent and normalized text. Primary validation/test exclude the entire query if normalized text occurs in the training index; complete populations secondary. Keep official labels including cross-split conflicts, report them, do not relabel. Validation/test duplicates do not enter mining, calibration or training. No outcome-dependent exclusions.'

def ingest():
    raw=P.read(P.OUT/'data/data_full.json');groups={};details=[];integrity={}
    for split,n,k in [('train',15000,100),('val',3000,20),('test',4500,30)]:
        values=raw[split];counts=Counter(l for _,l in values);assert len(values)==n and len(counts)==150 and set(counts.values())=={k}
        g=defaultdict(list)
        for i,(text,label) in enumerate(values):assert text.strip() and label!='oos';g[P.C.pilot.normalize(text)].append({'row':i,'label':label})
        groups[split]=g;integrity[split]={'rows':n,'intents':150,'per_intent':k,'normalized_duplicate_groups':sum(len(v)>1 for v in g.values()),'ambiguous_normalized_groups':sum(len({r['label'] for r in v})>1 for v in g.values())}
        P.I.atomic_write(P.OUT/f'data/{split}.csv',lambda p,values=values:write_csv(p,values))
    assert integrity['train']['normalized_duplicate_groups']==0
    for a,b in [('train','val'),('train','test'),('val','test')]:
        shared=sorted(set(groups[a])&set(groups[b]));conflicts=0
        for norm in shared:
            labels={r['label'] for r in groups[a][norm]+groups[b][norm]};conflicts+=len(labels)>1
            details.append({'splits':[a,b],'normalized_text':norm,a:groups[a][norm],b:groups[b][norm],'label_conflict':len(labels)>1})
        integrity[a+'_'+b]={'shared_normalized_texts':len(shared),'queries_in_latter_split':sum(len(groups[b][k]) for k in shared),'label_conflicts':conflicts}
    P.C.EXPECTED_SHA=P.I.sha256(P.C.TRAIN_CSV)
    for split in ['val','test']:
        overlap=[i for i,(t,l) in enumerate(raw[split]) if P.C.pilot.normalize(t) in groups['train']]
        P.save(P.OUT/f'{split}_population.json',{'all_ids':list(range(len(raw[split]))),'overlap_ids':overlap,'primary_ids':[i for i in range(len(raw[split])) if i not in set(overlap)],'rule':RULES})
    rev=P.read(P.OUT/'data/revision.json')['revision']
    report={'dataset':'official CLINC150 full in-scope only','repository':'https://github.com/clinc/oos-eval','revision':rev,'upstream_file':f'https://github.com/clinc/oos-eval/blob/{rev}/data/data_full.json','license':'Creative Commons Attribution3.0 Unported (upstream LICENSE retained)','citation':'Larson et al.2019, An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction, EMNLP-IJCNLP, https://aclanthology.org/D19-1131/','sha256':{p.name:P.I.sha256(p) for p in (P.OUT/'data').iterdir() if p.is_file()},'integrity':integrity,'cross_split_details':details,'excluded_oos':{s:len(v) for s,v in raw.items() if s.startswith('oos_')},'rules':RULES,'human_semantic_ambiguity':'not annotated; exact normalized label conflicts inspected, semantic ambiguity not inferred','utc':P.now()}
    P.save(P.OUT/'dataset_integrity.json',report)
    (P.OUT/'DATASET_PROVENANCE_AND_INTEGRITY.md').write_text('# CLINC150 provenance and integrity\n\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return report

def write_csv(path,values):
    with path.open('w',encoding='utf-8',newline='') as f:w=csv.writer(f);w.writerow(['text','category']);w.writerows(values)

def caches():
    rows,index,_=P.data();norm=[P.C.pilot.normalize(r['text']) for r in rows];labels=[r['category'] for r in rows];intent=defaultdict(list)
    for i,l in enumerate(labels):intent[l].append(i)
    other={l:[i for i in index if labels[i]!=l] for l in intent}
    P.save(P.C.CACHE/'split.json',{'index':index,'valid':[],'official_validation_separate':True,'train_sha256':P.C.EXPECTED_SHA,'dataset':'CLINC150','revision':P.read(P.OUT/'dataset_integrity.json')['revision']})
    for name,obj in [('intent_rows',intent),('other_rows',other),('ambiguous_copies',{})]:P.save(P.C.CACHE/(name+'.json'),dict(obj))
    X,terms,idf=P.fitted_lexical(rows,index);pools={};start=time.perf_counter()
    for first in range(0,P.N,128):
        scores=(X[first:first+128]@X.T).toarray();order=P.C.rank_scores(scores,P.N)
        for j,rank in enumerate(order):
            a=first+j;pools[str(a)]=[int(n) for n in rank if labels[n]!=labels[a] and norm[n]!=norm[a]][:20]
        if first%2048==0:print('lexical mining',first,'/',P.N,flush=True)
    P.save(P.C.CACHE/'lexical_pool.json',pools)
    for seed in P.SEEDS:
        rng=P.C.rng_positive(seed);positive={str(a):rng.choice([i for i in intent[labels[a]] if norm[i]!=norm[a]]) for a in index}
        rng=P.C.rng_anchor(seed);orders=[]
        for _ in range(2):o=index.copy();rng.shuffle(o);orders.append(o)
        P.save(P.C.CACHE/f'positives_{seed}.json',positive);P.save(P.C.CACHE/f'anchor_order_{seed}.json',orders)
        cache={'orders':orders,'positives':positive,'pools':pools,'other_rows':other,'copies':{},'norm':norm,'cat':labels}
        for arm in ['random','lexical','mixed']:
            tuples=[]
            for epoch in range(2):
                t,_=P.T.build_epoch_tuples(rows,index,seed,arm,epoch,cache);tuples.append(np.asarray([[a,p,*n] for a,p,n in t],dtype=np.int32))
            a=np.stack(tuples)
            def writer(p,a=a):
                with p.open('wb') as f:np.savez_compressed(f,tuples=a)
            P.I.atomic_write(P.OUT/f'tuples/{arm}_s{seed}.npz',writer)
    P.save(P.OUT/'cache_manifest.json',{'dataset':'CLINC150','mining_train_only':True,'mining_seconds':time.perf_counter()-start,'train_sha256':P.C.EXPECTED_SHA,'files':{p.name:P.I.sha256(p) for p in P.C.CACHE.iterdir() if p.is_file()},'tuples':{p.name:P.I.sha256(p) for p in (P.OUT/'tuples').iterdir() if p.is_file()}})

def calibration():
    P.training_guard();rows,index,_=P.data();torch.set_num_threads(1);model,tok=P.C.load_base_model('cuda');digest=P.state_digest(model.state_dict())
    F=P.C.encode_texts(model,tok,[r['text'] for r in rows],'cuda');identity=P.I.embedding_identity(P.C.MODEL_DIR/'model.safetensors',index,'index');identity['dataset']='CLINC150'
    P.I.save_embeddings(P.OUT/'local/frozen_index.npy',F,identity,[r['category'] for r in rows]);z=[];tuples=[]
    for seed in P.SEEDS:
        file=P.OUT/f'tuples/mixed_s{seed}.npz';a=np.load(file,allow_pickle=False)['tuples'];tuples.append({'seed':seed,'file_sha256':P.I.sha256(file),'content_sha256':P.arrays_digest(a)})
        for b in a:z.append(np.column_stack([np.einsum('ij,ij->i',F[b[:,0]],F[b[:,k]],dtype=np.float64) for k in range(1,6)])/P.C.TAU)
    z=np.concatenate(z);assert z.shape==(150000,5);r=P.solve(z);P.I.atomic_npy(P.OUT/'local/calibration_logits.npy',z)
    r.update(calibration_tuples=len(z),temperature=P.C.TAU,training_only=True,initial_model_state_sha256=digest,frozen_index_sha256=P.I.sha256(P.OUT/'local/frozen_index.npy'),train_sha256=P.C.EXPECTED_SHA,tuple_fingerprints=tuples,logits_sha256=P.I.sha256(P.OUT/'local/calibration_logits.npy'),procedure='Exact Phase5 solve/measures functions;5seeds×2epochs×15000anchors; FP32Frozen embeddings,float64 dots/roots; targetpooledhard.5,wh+wr2,positive1; Uniformmatchesinitialmeannegative mass only')
    P.save(P.OUT/'calibration.json',r);print('calibration',r['weights'],flush=True)

def freeze():
    cal=P.read(P.OUT/'calibration.json');entries=[];stamp=P.I.sha256(P.C.TRAIN_CSV)[:10];rid='P6A-'+stamp
    for seed in P.SEEDS:
        for condition in P.METHODS:
            arm=condition if condition in ['random','lexical'] else 'mixed';file=P.OUT/f'tuples/{arm}_s{seed}.npz';a=np.load(file,allow_pickle=False)['tuples']
            config=P.I.protocol(arm,seed);config.update(arm=condition,torch_seed=seed,dataset='CLINC150',dataset_revision=P.read(P.OUT/'dataset_integrity.json')['revision'],tuple_file=str(file),tuple_file_sha256=P.I.sha256(file),tuple_content_sha256=P.arrays_digest(a),initial_model_state_sha256=cal['initial_model_state_sha256'],loss_config={'formula':'explicit weighted InfoNCE with positive1; logsourceweights; unityCE fastpath','weights':cal['weights'].get(condition,[1.,1.])},calibration_sha256=P.I.sha256(P.OUT/'calibration.json'),sampling_policy=arm)
            entries.append({'run_id':f'{rid}_{condition}_s{seed}','condition':condition,'seed':seed,'tuple_content_sha256':P.arrays_digest(a),'config':config,'config_fingerprint':P.I.fingerprint(config)})
    r={'experiment_id':rid,'dataset':'CLINC150','frozen_utc':P.now(),'runs':entries,'training_runs':25,'anchors':P.N,'updates_per_run':P.UPDATES,'dataset_manifest_sha256':P.I.sha256(P.OUT/'dataset_integrity.json'),'primaries':[{'id':'C1','left':'lexical','right':'random'},{'id':'C2','left':'sbcl','right':'vanilla'},{'id':'C3','left':'sbcl','right':'uniform'}],'test_primary':'normalized-overlap-excluded Acc1','weights':cal['weights'],'environment':P.I.environment()}
    protocol=f'''# Phase6A CLINC150 frozen protocol\n\nFrozen before any model outcome, UTC{r['frozen_utc']}.\n\n{RULES}\n\nOfficial15000train/3000val/4500test; 150intents, OOS excluded. All15000 retained:1876updates,938per epoch,finaleffectivebatch8. Same pinnedMiniLMrevision{P.C.MODEL_REV},meanpool/L2,maxlen64,tau.05,explicit1positive+4neg,noinbatch,AdamW2e-5,betas.9/.999,eps1e-8,wd.01,micro4/effective16,twoepochs,BF16train/FP32eval. Seeds13,29,43,71,101,allarmsTorch s. No checkpoint/seed/configselection.\n\n25runs:Random4uniformeligible;Lexical4fromtrain-onlyTop20;Vanilla2lexical+2random outsidewholeTop20;Uniform/SBCL exactsameMixedtuples/inputorder/init. Original auditedrng_negative armstreams and rng_positive/anchor retained; CLINC Mixed uses original Mixed stream, not Phase4 nested-dose backfill.\n\nCalibration exactPhase5 solve on150000Frozen trainingtuples, no val/test; SBCLpositive1,wh+wr2,pooledhardtarget.5;Uniforminitialmeannegative massmatchesSBCL. Exactweights in calibration.json/registry; no Banking77numericalweighttransfer. Weights frozen acrossallseeds. Initializationmatching doesnotcontrolonline dynamics orper-tuple distributions;50/50notassumedoptimal.\n\nEvaluatevalidation first; afterall25 training+validationcomplete, freeze checkpointSHA evaluationregistry, then unlocktest. TFIDF/Frozen single deterministicbaselines, not5fittedseeds. Everymodel:Acc1/3/5,MRR10,macrointentAcc1,fullindexmargin,commonunweightedrandom/hardpanelloss/margin. Complete andtrain-normalized-overlap-excluded; latterprimary. No fullranking arrays saved.\n\nPanelprocedure unchangedPhase3/6:eachsplit resetspositive760704/random760705/hard760706; sameintentpositivewithdifferentnorm;4differentintent/distinctnormneg;hardrandomsamplefromeligibleTFIDFTop20;allcandidatestrainingonly,sametuplesforallmodels. TFIDFtrainedonindexonly;stableoriginalrowties round12. BaselineTFIDF scoresuse same sparse pilotfeatures/idf.\n\nPrimarytestAcc1 family: C1Lexical−Random,C2SBCL−Vanilla,C3SBCL−Uniform;querypairedbootstrap95%CI(unadjusted),two-sidedrandomization10000each,seed7607resetpercontrast/population;1000signthen1000bootstrap repeated10,querykeeps5fittedpairs. Holm3;allpairedseedmeans/sampleSD/differencesreported. Otherendpoints,fullpopulation,validation,RandomcomparisonsbeyondC1,intents/subsets/localmetrics descriptive. Noequivalenceor seed-populationCI.\n\nNegativehardness:Frozencosines forallactualsampledtrainingtuples; diversity:peranchor2epochnegativeintentcountentropy/log149,effectiveintents,pooledintentcoverage. Onlineprobabilities computedfromactualoptimizedforwardusingexistingdetachedRNG-freeinstrumentation;pure-sourceHcounts0/4,mixed2. Absent-sourcecosines/maxstored0andmustbeinterpretedasnotapplicable. Meanper-tuplefractionandratioofpooledmassesdistinguished. Commonpanelsareconstructeddiagnostics,notallnaturallyhardqueries;nohumanfalse-negativeclaimorparametergradientattribution.\n\nQuery/intentanalyses(all150):bothcorrect/bothwrong/left-only/right-only,perquery5seedeffects,marginchanges,TFIDFsuccess/failure. Descriptivecase selection:maxexclusive-seedcountthensmallestID;includeunfavorable/bothwrong. DifferencesbetweenCLINCandBanking77reportedwithoutforcingdirection/causalstory. Compareprocedures acrossdatasets,notzero-shottransferoruniversal generalization.\n\nAll25mustvalidate1876finiteupdates/120000negativecounts/30000anchors,tuple/config/source/environment/checkpointfingerprints,allcalconstraints,testgateandallmetrics. Preserveallresults/failures. Trainingfailuremayresumecommittedepochwithsameconfig/RNG;nooutcome-basedretrain. NoAdaptive/newencoder/search/PPT/finalreport. ExistingBanking77filesandlock/environmentstayimmutable.\n'''
    (P.OUT/'EXPERIMENT_PROTOCOL.md').write_text(protocol,encoding='utf-8');P.save(P.OUT/'EXPERIMENT_REGISTRY.json',r)
    P.save(P.OUT/'protocol_lock.json',{'definitions':{n:P.I.sha256(P.OUT/n) for n in ['EXPERIMENT_PROTOCOL.md','EXPERIMENT_REGISTRY.json','calibration.json','dataset_integrity.json','cache_manifest.json']},'core_source_hashes':P.core_hashes(),'utc':P.now(),'adapter':'AST-selected immutable audited definitions; only9000/563/1126/1127/18000constants adapt to15000/938/1876/1877/30000, plus source-awarepure-armonline instrumentation; exact optimization unchanged'})
    print('FROZEN',rid,len(entries),'runs, updates',P.UPDATES,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['data','cache','calibrate','freeze']);args=p.parse_args()
    with threadpool_limits(limits=1):{'data':ingest,'cache':caches,'calibrate':calibration,'freeze':freeze}[args.stage]()
