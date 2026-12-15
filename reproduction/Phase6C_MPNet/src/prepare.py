"""Frozen MPNet train embeddings/calibration and prespecified25-fit registration."""
import copy,shutil
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import adapter as P
PROTOCOL='''# Phase6C MPNet fixed-protocol encoder robustness

Twenty-five newBanking77fits:OriginalRandom/LexicalHard/VanillaMixed/Uniform/FixedSBCL×seeds13,29,43,71,101. FrozenMPNet baseline one deterministicencoder. Fixedmethod remainsSBCL; noAdaptive/targetsearch/hyperparameter tuning/newdataset/PPT/finalreport.
Encoder all-mpnet-base-v2 pinned revision and768D/tokens/config/license/weightSHA in MODEL_PROVENANCE.json. Correctattention-maskmean/L2; maxlen64 rather than upstreamdefault384. Othertraining protocol unchanged:1fixedpositive/4explicitnegatives,noinbatch,tau.05,AdamW2e-5,betas.9/.999,eps1e-8,wd.01,2epochs1126updates,effective16/micro4,BF16train/FP32eval,finalepoch,noearlystoppingorcheckpointselection. SharedTorch s in ALL arms. SameBank9000index/1003validation/3080test andoldTFIDFTop20 cache.
Exact originalRandom tuples fromPhase4original_random;Lexical tuples fromPhase4hard100_shared (identical oldlexical samplingsequence);MixedC/D/E exactPhase5Hard50 tuples,including sourceorder2hard+2random outsideentireTop20, sharedinputs/init/Torchseed. HistoricalMiniLMLexical usedTorch s+1; currentLexical uses s, so corresponding historicaltest contrast is not purearchitecturecausal comparison. Phase4sharedseedMiniLMvalidation is additional clearlysplit-labelled context. HistoricalMixed RNG is not Phase5Hard50; do not interchange.
Recompute the EXACT Phase5 training-onlyFrozen calibration algorithm on90000MPNet tuples:fiveMixedseeds×twoepochs,FP32normalizedembeddings,float64dots/logits/root,positive1,wh+wr2,pooledhardtarget.5,positiveweights. Uniformmatchesinitialmean totalnegative mass. Freeze fullprecisionweights before newoutcomes. Initializationmatching is notonline/pertuplemassmatching;50%notprovenoptimal. NoMiniLMnumericweighttransfer.
Trainall25registeredconfigswithoutselection/tuning. Benchmark FIRST fullRandoms13 run,retain itasregisteredfit; ifresourcefailure/constraintsmaterial reportratherthanchangeprotocol. Existingfinal/resume semantics retained;C-driveprojectstore with55GiB pretrainingheadroom, nooldartifactdeletion, nofullrank or duplicate modeldownloads. Storageonlyengineeringchange.
Evaluatevalidation first. Afterall25training+validation complete, freeze finalcheckpointSHA registry before newofficialtest predictions. Mainpopulation3073 excludes exactlythe7originalnormalizedindex-overlap queryIDs;full3080 separately. Sameoriginalnormalize/rankinground12stableoriginalrowties,exhaustive9000 candidates,FP32encoding, attentionmaskmean/L2. Benchmarkpreviouslyused,notuntouchedindependentconfirmation. Frozenbaseline evaluatedonce,not5seedreplicas.
ReusePhase3commonvalidation diagnostic tuples andPhase6test tupledefinitions (fingerprintsandconstructionalreadyfixed); allpositives/negativesindexonly,sameIDsallencoders. OriginalUNWEIGHTEDInfoNCEpanel loss/margin,fullindexmargin,Acc1/3/5,MRR10,macroaccuracy;negativehardness/FrozenMPNetcosines andintentdiversity onactualregisteredtuples;onlineoptimized-forwardprobabilities andtotalnegative mass,sourcedriftwithtuplemeanversuspooled distinguished. Probabilities/logitcoefficientsnotparametergradient contributions.
ThreeprimarytestAcc1contrasts:C1Lexical−OriginalRandom,C2FixedSBCL−Vanilla,C3FixedSBCL−Uniform. Main3073only;pairedquerybootstrap95%unadjustedCI/two-sidedrandomization10000each,seed7607resetpercontrast,1000signthen1000bootstrap×10;retainallfivepairsperquery. Holm3,allfivepairedseedresults/mean/sampleSD. Queryconditionalonfits,notseed-populationCI. Validation/full3080/otherendpoints/othercomparisonsandquery-intentanalysis descriptive. Nosubgroup/config/seedselection;null/unfavorableresultspreserved,noequivalenceclaims.
ComparecorrespondingMiniLMeffects with matchingdefinition/splitlabels,notjustabsolutemodelscores. C1MiniLMhistoricaltestdifferentTorchpolicyexplicit; currentMiniLMP4sharedseedvalidationcontextseparate. Pretrainedrepresentations,tokenization,parametersize andoptimizationalso differ;noarchitecture-onlyattributionorclaimofoptimallytunedencodercomparison.
Completionrequires25valid1126-updatefits/18000anchors/72000negative draws,tuple/init/source/config/env/encoderweightsand768Dcacheidentities,allvalidation/testmetrics,3Holmstats/manifest hashes;sourcefinite/correctness/GPUBF16/pooling tests beforetraining. PreservealloldBanking77/CLINC150/adaptive evidence. StopafterPhase6C.
'''
def calibrate():
    P.no_evaluation_guard();rows,index,valid=P.data();model,tok=P.C.load_base_model('cuda');state=P.state_digest(model.state_dict());F=P.C.encode_texts(model,tok,[rows[i]['text'] for i in index],'cuda');assert F.shape==(9000,768)
    path=P.ASSETS/'frozen_index.npy';P.I.save_embeddings(path,F,P.I.embedding_identity(P.C.MODEL_DIR/'model.safetensors',index,'index'),[rows[i]['category'] for i in index]);pos={a:k for k,a in enumerate(index)};parts=[];fingerprints=[]
    for seed in P.SEEDS:
        e,file,a=P.tuple_source(seed,'vanilla');t=np.array([pos[int(v)] for v in a.ravel()]).reshape(a.shape)
        for b in t:parts.append(np.column_stack([np.einsum('ij,ij->i',F[b[:,0]],F[b[:,k]],dtype=np.float64) for k in range(1,6)])/P.C.TAU)
        fingerprints.append({'seed':seed,'tuple_file_sha256':P.I.sha256(file),'tuple_content_sha256':P.arrays_digest(a)})
    z=np.concatenate(parts);assert z.shape==(90000,5);result=P.solve(z);P.I.atomic_npy(P.ASSETS/'calibration_logits.npy',z)
    result.update(training_only=True,calibration_tuples=90000,initial_model_state_sha256=state,initial_model_parameters=sum(p.numel() for p in model.parameters()),encoder=P.PROV['repository'],revision=P.C.MODEL_REV,embedding_dimension=768,frozen_index_sha256=P.I.sha256(path),frozen_sidecar_sha256=P.I.sha256(path.with_suffix('.json')),logits_sha256=P.I.sha256(P.ASSETS/'calibration_logits.npy'),tuple_fingerprints=fingerprints,train_sha256=P.I.sha256(P.C.TRAIN_CSV),procedure='UnchangedPhase5solve/measures onMPNetFrozen training embeddings; no validation/test/calibration transfer')
    P.save(P.OUT/'calibration.json',result);print('CALIBRATION',result['weights'],flush=True)
def register():
    if (P.OUT/'EXPERIMENT_REGISTRY.json').exists():P.registry();return
    assert shutil.disk_usage(P.ASSETS).free>55*2**30
    cal=P.read(P.OUT/'calibration.json');rid='P6C-'+P.C.MODEL_REV[:8]+'-'+P.I.sha256(P.OUT/'calibration.json')[:8];entries=[]
    for seed in P.SEEDS:
        paired=None
        for condition in P.METHODS:
            old,file,a=P.tuple_source(seed,condition)
            if paired is None:paired=a[:,:,:2].copy()
            else:assert np.array_equal(paired,a[:,:,:2])
            arm=condition if condition in ['random','lexical'] else 'mixed';config=P.I.protocol(arm,seed);config.update(arm=condition,torch_seed=seed,encoder=P.PROV['repository'],embedding_dimension=768,stage='fixedprotocol_crossencoder_robustness',tuple_file=str(file),tuple_file_sha256=P.I.sha256(file),initial_model_state_sha256=cal['initial_model_state_sha256'],loss_config={'formula':'originalPhase5weightedexplicitInfoNCE','weights':cal['weights'].get(condition,[1.,1.]),'positive_weight':1.},phase6c_core_source_hashes=P.core_hashes(),calibration_sha256=P.I.sha256(P.OUT/'calibration.json'))
            entries.append({'run_id':f'{rid}_{condition}_s{seed}','condition':condition,'seed':seed,'config':config,'config_fingerprint':P.I.fingerprint(config),'tuple_content_sha256':P.arrays_digest(a),'tuple_source_run_id':old['run_id'],'run_directory':str(P.RUNS/f'{rid}_{condition}_s{seed}')})
    for seed in P.SEEDS:
        c=[e for e in entries if e['seed']==seed and e['condition'] in ['vanilla','uniform','sbcl']];assert len({e['tuple_content_sha256'] for e in c})==1
    (P.OUT/'EXPERIMENT_PROTOCOL.md').write_text(PROTOCOL,encoding='utf-8')
    P.save(P.OUT/'EXPERIMENT_REGISTRY.json',{'experiment_id':rid,'frozen_utc':P.now(),'runs':entries,'planned_full_fits':25,'encoder':P.PROV,'weights':cal['weights'],'storage':P.PLAN,'dataset':{'train_sha256':P.I.sha256(P.C.TRAIN_CSV),'test_sha256':P.I.sha256(P.C.TEST_CSV),'split_sha256':P.I.sha256(P.C.CACHE/'split.json')},'primary_contrasts':[{'id':'C1','left':'lexical','right':'random'},{'id':'C2','left':'sbcl','right':'vanilla'},{'id':'C3','left':'sbcl','right':'uniform'}],'environment':P.I.environment()})
    P.save(P.OUT/'protocol_lock.json',{'definitions':{n:P.I.sha256(P.OUT/n) for n in ['EXPERIMENT_REGISTRY.json','EXPERIMENT_PROTOCOL.md','calibration.json','MODEL_PROVENANCE.json','model_loading_check.json','storage_plan.json']},'core_source_hashes':P.core_hashes(),'utc':P.now()});print('FROZEN',rid,'25models',flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['calibrate','register']);args=ap.parse_args();torch.set_num_threads(1)
    with threadpool_limits(limits=1):{'calibrate':calibrate,'register':register}[args.stage]()
