"""Freeze methods and evaluation definitions before any new test predictions."""
import shared6 as P
PROTOCOL='''# Final frozen evaluation protocol

Frozen-method follow-up on a previously used Banking77 benchmark, NOT untouched independent confirmation. No training, checkpoint selection, adaptive weighting or tuning.25 evaluations: five seeds13,29,43,71,101 for Phase5 Vanilla/Uniform/SBCL and Phase4 Original/Restricted Random; final checkpoints only. Weights taken from full-precision Phase5 calibration JSON, never rounded report text.

## Retrieval and primary population
Fixed9000 training/index IDs, MiniLM revision1110a243fdf4706b3f48f1d95db1a4f5529b4d41, tokenizer/maxlen64/attention-mask mean/L2, FP32 no-autocast eval batch256, exhaustive cosine, float64 round12 and stable original-index-row ties. Reuse compatible fingerprinted FP32 index embeddings; new test embeddings tied to checkpoint/config/test/index/source/environment identities. No full-ranking files retained.
Main population: test queries whose normalized text is absent from fixed index (expected3073); exclude WHOLE queries, not index candidates. Preserve all3080 as comparability/robustness population. Normalization uses original pilot.normalize. Freeze overlap IDs from this definition before model outputs; assert exactly7. All77 intents remain. Acc1/3/5,MRR10, macro intent Acc1 and exhaustive max-relevant minus max-nonrelevant margins for both populations.

## Primary statistics
C1 SBCL−Vanilla, C2 SBCL−Uniform on DUPLICATE-EXCLUDED Acc1. All five paired seed outcomes retained per query.10000 two-sided sign randomizations and10000 paired query percentile bootstraps, default_rng7607;1000 signs then1000 bootstrap draws, repeated ten batches, restart per contrast/population/endpoint. Report all five paired differences, mean/sampleSD, unadjusted95% query CIs and Holm p for two main Acc1 comparisons at.05. Conditional fitted-model query uncertainty, not seed-population inference. No equivalence/noninferiority claim. Full-test same comparisons and MRR/Acc3/5 secondary/unadjusted; Random comparisons descriptive, no success-based method selection.

## Common panels, fixed before model diagnostics
Exactly Phase3 construction procedure, newly invoked on test IDs0..3079 in order with RNG resets: positive Random(760704), random negatives Random(760705), lexical Random(760706). Index only, normalized anchor copies excluded, positive same gold intent, negatives different gold intent. Positive chosen uniformly;4 random negatives sampled from all eligible; lexical from original index-fitted TFIDF top20 ranked round12/row tie, sampled4. Same tuple IDs for every encoder. Unweighted5-way InfoNCE tau.05 and positive−maxnegative margin, never modified training objectives. Test queries evaluation anchors only. Panels include all queries, report main filtered3073 and full3080; constructed diagnostics are not naturally difficult-query populations. TFIDF success uses original index-fitted scorer/all-index top1 round12 ties, independent of encoder outcomes.

## Descriptive robustness and deterministic cases
For SBCL−Vanilla and SBCL−Original (also retain SBCL−Uniform), both correct/wrong, exclusive wins/losses, per-query seed counts and margin changes; fixed TFIDF success/failure and all77 intent support/effects, no individual-intent significance tests or selection. Main3073 primary for these analyses. Cases: for each comparator select one smallest-query-ID among maximal exclusive SBCL win-seed count and one among maximal loss-seed count; among remaining both-wrong queries choose maximal comparator+SBCL wrong-seed count then smallest ID. If category absent, record absence; no replacement selected for attractive wording. Save query/top10 evidence for seed13 with a machine-draft interpretation, not human annotation.

## Verification and drift scope
Before official evaluation, independently verify Phase5 completion/config/tuple/calibration/online/prediction evidence and recompute validation C1/C2 and Holm; rerun focused original tests excluding optimizer-update tests (no training). Material loss/config/calibration/validation-stat defect blocks test evaluation. Existing13-test evidence including CUDA instrumentation/RNG test reviewed, no claim to rerun full training. Initial-mode drift probes use first16 actual tuples per seed, original micro4, base weights and Torch s: evalFP32,evalBF16,trainBF16 forwards ONLY, no backward/optimizer; compare actual initial online rows and model/RNG logging-on/off behavior without parameter updates. Full training trajectories use existing logs; Frozen/final exact logsumexp source gaps use cached index embeddings. Intermediate checkpoints/per-tuple training logits are unavailable, so no invented trajectory or parameter-gradient decomposition.

## Completion and interpretation
25 checkpoint/index/test/query/panel manifests with hashes, ID alignment and finite outputs; compatible cache reuse only. No modification of older artifacts. Any failures preserved. New benchmark effects do not turn this previously used test into independent confirmation; local/global trade-offs, seed variability, count/mass distinction and counterexamples retained. Source probability drift is not proof of performance causation; incomplete human annotations cannot establish false negatives. Unified60 full-training-run registry identifies repeated/bitwise-reproduced controls; Frozen/TFIDF/RRF are not fitted seed replicates. Adaptive SBCL design only, target not chosen from test accuracy. Stop after scientific review materials, no PPT or final report.
'''
def main():
    P.OUT.mkdir(exist_ok=True)
    if (P.OUT/'freeze_lock.json').exists():P.registry();print('Frozen Phase6 definitions retained');return
    for n in ['logs','tables','runs','figures','local']:(P.OUT/n).mkdir(exist_ok=True)
    p5=P.read(P.ROOT/'Phase5_Experiments/EXPERIMENT_REGISTRY.json');p4=P.read(P.ROOT/'Phase4_Experiments/EXPERIMENT_REGISTRY.json');cal=P.read(P.ROOT/'Phase5_Experiments/calibration.json')
    entries=[]
    for phase,r,conditions in [(5,p5,['vanilla','uniform','sbcl']),(4,p4,['original_random','restricted_random'])]:
        for e in r['runs']:
            if e['condition'] not in conditions:continue
            d=P.ROOT/f'Phase{phase}_Experiments/runs'/e['run_id'];m=P.I.validate_training(d,e['config'])
            entries.append({'evaluation_id':f'P6_{e["condition"]}_s{e["seed"]}','method':e['condition'],'seed':e['seed'],'source_phase':phase,
                'run_id':e['run_id'],'directory':str(d),'checkpoint_sha256':m['artifacts']['final.pt'],'config':e['config'],
                'config_fingerprint':e['config_fingerprint'],'training_manifest_sha256':P.I.sha256(d/'manifest.json'),
                'index_embedding_sha256':P.I.sha256(d/'index_embeddings.npy'),'index_metadata_sha256':P.I.sha256(d/'index_embeddings.json')})
    assert len(entries)==25
    rows,index,valid=P.train_data()
    r={'evaluation_id':'phase6_frozen_v1','frozen_utc':P.now(),'evaluations':entries,'planned_evaluations':25,'seeds':P.SEEDS,
       'weights':cal['weights'],'calibration_sha256':P.I.sha256(P.ROOT/'Phase5_Experiments/calibration.json'),
       'dataset':{'train_sha256':P.I.sha256(P.C.TRAIN_CSV),'test_sha256':P.I.sha256(P.C.TEST_CSV),'split_sha256':P.I.sha256(P.C.CACHE/'split.json'),'index_ids':index,'validation_ids':valid},
       'model_revision':P.C.MODEL_REV,'model_assets':P.I.model_assets(),'environment':P.I.environment(),
       'primary_population':'3073 normalized-nonoverlap test queries','primary_contrasts':{'C1':['sbcl','vanilla'],'C2':['sbcl','uniform']},
       'primary_endpoint':'duplicate_excluded_test_acc1','stats_seed':7607,'draws_each':10000,'no_new_training':True}
    P.save(P.OUT/'EXPERIMENT_REGISTRY.json',r)
    (P.OUT/'FINAL_EVALUATION_PROTOCOL.md').write_text(PROTOCOL,encoding='utf-8')
    spec='# Frozen SBCL method specification\n\n'+(P.ROOT/'Phase5_Experiments/METHOD_SPECIFICATION.md').read_text(encoding='utf-8')
    spec+='\n## Exact frozen calibration and provenance\n\n```json\n'+__import__('json').dumps({'weights':cal['weights'],'calibration_fingerprints':{k:v for k,v in cal.items() if 'sha256' in k or k=='tuple_fingerprints'},'root_algorithms':{'sbcl':cal['sbcl_root'],'uniform':cal['uniform_logc_root']}},indent=2)+'\n```\n\nCheckpoint/config/seed/dataset/environment identities for all25 models are frozen in EXPERIMENT_REGISTRY.json. No model is selected by new test results.\n'
    (P.OUT/'FROZEN_METHOD_SPECIFICATION.md').write_text(spec,encoding='utf-8')
    names=['EXPERIMENT_REGISTRY.json','FINAL_EVALUATION_PROTOCOL.md','FROZEN_METHOD_SPECIFICATION.md']
    P.save(P.OUT/'freeze_lock.json',{'definition_sha256':{n:P.I.sha256(P.OUT/n) for n in names},'locked_utc':P.now(),'timing':'Before new Phase4/5 official test predictions; test CSV read only for file fingerprint so far.'})
    print('FROZEN25 checkpoints and full-precision method; Phase5 verification required before test reads.',flush=True)
if __name__=='__main__':main()
