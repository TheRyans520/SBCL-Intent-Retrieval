"""Freeze15 prescribed adaptive fits, exact Phase5 references, and four contrasts."""
import copy,shutil
import adapter as P

METHOD='''# Phase6B method: detached per-tuple redistribution with matched B

Current logits z=[positive,h1,h2,r1,r2]=cosine/.05. Fixed Banking77 SBCL full-precision wh0/wr0 come from the immutable Phase5 calibration.json; positiveweight1.
Use FP32 detached d=stopgrad(z). logH=LSE(dh),logR=LSE(dr),logB=logaddexp(logwh0+logH,logwr0+logR).
Adaptive rho=.30/.50:logwh=logrho+logB−logH;logwr=log(1−rho)+logB−logR. DynamicUniform:logc=logB−logaddexp(logH,logR),applied to all4negatives.
L=LSE(z+[0,logwh,logwh,logwr,logwr])−zpos in FP32, weights/statistics detached. No differentiating through the weight generator; no sumweight2 constraint, clipping, smoothing, schedule or extra stochastic model forward.
For fixed inputlogits each method has identical negativepartition B and scalarforwardloss/positiveprobability/totalnegative mass to FixedSBCL, up to FP32roundoff. Conditional sourcefraction is rho inadaptive; DynamicUniform leaves H/(H+R) unchanged.
Let N=B/(exp(zpos)+B). Per-tuple logit gradients:positive=−N; adaptive hard_j=N*rho*exp(zhj)/H,random_j=N*(1−rho)*exp(zrj)/R. Uniform negative_j=N*exp(zj)/(H+R). Batchmean dividesbyanchors. Fixed gradient instead uses wh0*exp(zhj)/(exp(zpos)+B),wr0analogous. If differentiated through complete adaptive expression, the chainrule restores the FixedSBCL gradient; that is NOT the prescribed stop-gradient update rule.
Same-input Bmatching is a within-forward counterfactual, NOT equality of realized negative mass/loss across different optimization trajectories. Logged probabilities/logit coefficients are not parameter-gradient vector contributions.
Actual online diagnostics come from the optimized BF16/dropoutforward only. Source probabilities,masses,exactsourceLSEgap,target/partition/mass/loss residual maxima; per-update exact dynamicweight quantiles0/5/50/95/100; logweight histbins[-16,48]width1 plus explicitunder/overflow (diagnostic bins only, NOT clipping). Global histograms sumalltuplecounts; per-update quantiles must NOT be averaged as globalquantiles. Epoch-boundary resume retainsall1126rows andhistcounts. All validcosine-derived logits are finite in this log-domain construction; nonfinitevalues causefailure, never silentclipping.
'''
PROTOCOL='''# Phase6B frozen exploratory validation protocol

Explicit authority:15 full Banking77fits only. ConditionsAdaptive30/Adaptive50/DynamicUniform ×seeds13,29,43,71,101. Use EXACT Phase5 Hard50 orderedtuplefiles/sourcepositions/positives/anchors andpretrainedMiniLMinitialization;Torch s; same pinnedrevision1110a243fdf4706b3f48f1d95db1a4f5529b4d41,meanpool/L2,maxlen64,tau.05,explicit4neg/noinbatch,AdamW2e-5/defaultbetas.9/.999,eps1e-8,wd.01,effective16/micro4,BF16train/FP32eval,2epochs1126updates,finalcheckpoint. No sample/config/seedselection, extra targets, search, outcome-based retraining. Disposable GPUcorrectnesssmoke before fullruns is not a fitted outcome model; its cost recorded separately.
All official test data/results/workspaces prohibited by auditguard. No new test evaluation. Existing explored Banking77validation1003 is the ONLY performancepopulation; no untouchedconfirmatory/generalizationclaim.
Primaryendpoint validationAcc1. C1Adaptive30−FixedSBCL,C2Adaptive50−FixedSBCL,C3Adaptive30−DynamicUniform,C4Adaptive50−DynamicUniform. Pairedquerytwo-sidedrandomization/bootstrap10000each,seed7607,1000signdraws then1000bootstrapdraws repeated10;resetpercontrast;keep5modelpairs together perquery. Holm4 at.05,unadjusted95%percentileCI,allfivepaireddiffs/mean/sampleSD. Queryconditional,notseed-populationCI;nonsignificancenotequivalence.
Othermetrics/Random/panels/geometry/query,intents,TFIDFsubsets descriptive. Reuse Phase5Fixed/Vanilla andPhase4OriginalRandom/RestrictedRandom/Hard25 verifiedvalidationevidence, no historical re-encoding/re-audit or training. Same frozenPhase3commonvalidationrandom/hardpanels, original UNWEIGHTED InfoNCE/margins, exhaustive9000indexrankinground12stableties,Acc1/3/5,MRR10/fullindexmargins/native384Dgeometry. Candidate IDs/normalization/split unchanged; no new duplicate policy needed (validation/indexnormoverlap0).
Successconsideration: targetstable and numericaltests pass; assessglobalFixedandDynamicUniform comparisons withlocalcosts transparently. Targetachievementalone notutility. A favorable localresult alone is not globalimprovement. If neitheradaptiveimproves retainFixedSBCL as establishedworkingmethod, not universalbest. Any promisingexternaltest requires a separately frozenPhase6C proposal and newauthorization; NEVER automatically evaluate it here. No slides/finalreport.
Completion requires15validatedfinal/resumestates/optimizer1126counters/18000anchors/72000negative draws,allonline1126rowshashes,source/config/environment identities,sharedCDEinput/init/RNG,finiteweights/gradients,targetandpartitionresiduals,completevalidationqueriesandfourstatistics. Preservefailures, no silent clipping/patching outcomes.
'''

def main():
    P.OUT.mkdir(exist_ok=True)
    for n in ['runs','tables','figures','local','logs']:(P.OUT/n).mkdir(exist_ok=True)
    if (P.OUT/'EXPERIMENT_REGISTRY.json').exists():P.registry();return
    assert shutil.disk_usage(P.OUT).free>7*2**30,'Need room for15 preservedfinal/resume states plus evalcaches'
    refs=P.Base.registry();entries=[];rid='P6B-'+P.I.sha256(P.Base.OUT/'calibration.json')[:10]
    P.save(P.OUT/'reference_weights.json',{'weights':P.REF,'phase5_calibration_sha256':P.I.sha256(P.Base.OUT/'calibration.json'),'source':'Original full-precisionBanking77 SBCL, not CLINCweights'})
    for seed in P.SEEDS:
        old=next(e for e in refs['runs'] if e['condition']=='sbcl' and e['seed']==seed);_,path,t=P.Base.tuple_source(seed);assert old['config']['tuple_file_sha256']==P.I.sha256(path)
        for condition,item in P.CONDITIONS.items():
            config=copy.deepcopy(old['config']);config.update(arm=condition,stage='phase6b_stop_gradient_adaptive',phase6b_core_source_hashes=P.core_hashes(),loss_config={'formula':'FP32stopgradient_dynamic_logweights_matchedB','positive_weight':1.,'weights':{'kind':condition,'rho':item['rho'],'reference_fixed_weights':P.REF}})
            nonloss={k:v for k,v in config.items() if k not in ['arm','loss_config']}
            entries.append({'run_id':f'{rid}_{condition}_s{seed}','condition':condition,'seed':seed,'config':config,'config_fingerprint':P.I.fingerprint(config),'non_loss_fingerprint':P.I.fingerprint(nonloss),'tuple_content_sha256':old['tuple_content_sha256'],'reference_fixed_run_id':old['run_id']})
    for seed in P.SEEDS:assert len({e['non_loss_fingerprint'] for e in entries if e['seed']==seed})==1
    (P.OUT/'METHOD_SPECIFICATION.md').write_text(METHOD,encoding='utf-8');(P.OUT/'EXPERIMENT_PROTOCOL.md').write_text(PROTOCOL,encoding='utf-8')
    P.save(P.OUT/'EXPERIMENT_REGISTRY.json',{'experiment_id':rid,'frozen_utc':P.now(),'runs':entries,'planned_models':15,'primary_contrasts':[{'id':'C1','left':'adaptive30','right':'fixed'},{'id':'C2','left':'adaptive50','right':'fixed'},{'id':'C3','left':'adaptive30','right':'dynamic_uniform'},{'id':'C4','left':'adaptive50','right':'dynamic_uniform'}],'primary_endpoint':'exploredvalidationAcc1','reference_weights':P.REF,'environment':P.I.environment(),'phase5_registry_sha256':P.I.sha256(P.Base.OUT/'EXPERIMENT_REGISTRY.json'),'pre_training_free_disk_bytes':shutil.disk_usage(P.OUT).free})
    P.save(P.OUT/'protocol_lock.json',{'definitions':{n:P.I.sha256(P.OUT/n) for n in ['METHOD_SPECIFICATION.md','EXPERIMENT_PROTOCOL.md','EXPERIMENT_REGISTRY.json','reference_weights.json']},'core_source_hashes':P.core_hashes(),'utc':P.now()});print('FROZEN',rid,'15models',flush=True)

if __name__=='__main__':main()
