"""Register the prescribed three-condition experiment after training-only calibration."""
import shutil
import uuid
import phase5_shared as P
from calibration import calibrate
PROTOCOL='''# Phase5 locally registered exploratory SBCL protocol

Authority: user's Phase5 instruction. Post-hoc development beyond the original proposal; SBCL is a provisional name, with no literature novelty claim. New validation outcomes are not inspected before this registry is frozen. No official test access, extra configurations or automatic tuning.

## Fixed design
Three newly fitted conditions × five paired seeds13,29,43,71,101=15 fitted models. Vanilla Mixed, SBCL and Uniform Attenuation all read the EXACT SAME Phase4 Hard50 tuple file per seed: two epochs ×9000 ordered anchors, fixed positives, hard positions1–2 and random positions3–4 among negatives. Hard source original eligible TFIDF top20; random excludes entire top20. No new draws, pool or candidate reordering. No in-batch negatives. Original MiniLM revision1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer, mask mean/L2, maxlen64, tau.05, AdamW lr2e-5/betas(.9,.999)/wd.01/eps1e-8, effective16/micro4, BF16 training and FP32 evaluation, final epoch after exactly1126 updates. Torch seed s after loading common pretrained weights; all other training RNG behavior unchanged. All conditions have common initial tensor digest, tuples and non-loss config fingerprint. No schedule/early stopping.

## Objective and calibration frozen before outcomes
L=logsumexp([zpos,zh1+logwh,zh2+logwh,zr1+logwr,zr2+logwr])-zpos, z=cosine/.05. Positive weight1. Vanilla wh=wr=1; preserve audited CE identity kernel for exact historical-policy reproduction. Nonunit weights use explicit float32 stable logsumexp (float64 when inputs are float64), with log weights. Uniform assigns c to both sources using this same implementation.

Calibration is training/index only: all90000 Phase4 Hard50 tuples (five seeds × both epochs), common verified Frozen normalized FP32 index embeddings, float64 dot products/logits and softmax INCLUDING positive in denominator. SBCL: wh+wr=2, both positive; solve sum(p_h)/sum(p_h+p_r)=.50 by scipy brentq on wh in[1e-12,2-1e-12], xtol1e-14/rtol1e-14. Uniform: solve log(c) in[-40,40], xtol1e-13/rtol1e-14, so mean total negative mass equals calibrated SBCL mean. Residual tolerances1e-10. One pair of weights and one c shared by all runs, never adjusted during training. Exact source fingerprints, residuals and seed/epoch diagnostics saved. Targets apply to initial evaluation-mode Frozen calibration, not every dropout/BF16 training pass or final encoder. Root bracketing is numerical solution, not validation hyperparameter search.

## Actual online diagnostics
Every optimizer update, aggregate actual forward microbatches, detached without another forward or any RNG call. Save loss, ppos, total/hard/random negative probability masses, mean per-tuple hard fraction and ratio of pooled hard/negative mass, mean/max-within-tuple source cosines, largest negative/hard/random probabilities and negative-only maximum share, constant objective weights. Source derivatives dL/dzneg=pneg and dL/dzpos=ppos-1; cosine derivative includes1/tau. Logged derivative summaries are per-tuple quantities before batch averaging; they are NOT parameter-gradient source contributions. Microbatches weighted by number of anchors, including final effective8. Save full1126-update online rows in epoch-boundary resume and final CSV; no overlapping-window pseudo-replicates.

## Primary inference and secondary evidence
C1=SBCL minus freshly rerun Vanilla. C2=SBCL minus Uniform. Primary validation Acc1, all five paired seed differences/mean/sampleSD. Query-paired bootstrap and two-sided randomization each10000 draws, default_rng7607,1000 sign then1000 bootstrap draws repeated ten batches; restart per contrast/endpoint. All five fitted seeds retained per query. Holm two-comparison Acc1 family at.05; query percentile95% CIs unadjusted and conditional on these fitted models, not population-of-seeds intervals. Nonsignificance is not equivalence; this explored validation set is not independent confirmation.

Secondary/exploratory: Acc3/5,MRR10, full-index margins, common Phase3 fixed random/hard panels (ALWAYS ORIGINAL UNWEIGHTED InfoNCE), geometry/similarity gaps/centroids, paired query wins/losses, TFIDF success/failure subsets and all77 intent effects. Contextual Phase4 Original Random/Restricted Random/Hard25/Hard100-Shared are reused, explicitly not new fitted controls or direct loss-isolation comparisons. Common panels and TFIDF subsets fixed by existing IDs, no subgroup selection on new outcomes.

## Reproduction/completion
First full Vanilla run checked against corresponding Phase4 Hard50 before remaining matrix. Compare all five final states, losses, val top10 and metrics. Report every discrepancy. Flag any change in correctness/IDs or loss drift>1e-5 or maximum parameter difference>1e-5 for investigation; do not assume an environment/RNG cause. No changing objective to chase agreement after outcomes. Mathematical loss identity and actual BF16 instrumentation/gradients/RNG tests precede training. Atomic publication, source/config/environment hashes, finite1126 losses,72000 draws, optimizer counters, online rows/anchor coverage, fingerprinted index/val embeddings and evaluation hashes required. Keep failed attempts. Epoch-boundary resume restores all histories, optimizer and CPU/CUDA RNG. No full-ranking duplication.

## Interpretation rules
Global improvement with retained common hard-panel benefit supports usefulness in this studied development setting. SBCL superiority to Uniform adds evidence for source-specific weighting beyond INITIAL total-mass attenuation, but initialization matching does not control complete optimization dynamics. Similar improvements by both do not identify source balancing. Retrieval improvement with lost local benefits is a trade-off. Improvement versus Mixed while still below Random is partial recovery. Null/unfavorable results trigger analysis of actual online allocation/geometry, never forced success or extra tuning. No equivalence/causal mediation/novelty claims. Stop after Phase5 review materials and recommendation, no Phase6 experiments.
'''

def main():
    P.OUT.mkdir(exist_ok=True)
    if (P.OUT/'EXPERIMENT_REGISTRY.json').exists():P.registry();print('Existing frozen Phase5 registry retained');return
    for n in ['logs','runs','tables','figures','local']:(P.OUT/n).mkdir(exist_ok=True)
    (P.OUT/'EXPERIMENT_PROTOCOL.md').write_text(PROTOCOL,encoding='utf-8')
    cal=calibrate();model,_=P.C.load_base_model('cpu');initial=P.state_digest(model.state_dict());del model
    identifier='P5-'+uuid.uuid4().hex[:12];entries=[];checks=[]
    for seed in P.SEEDS:
        old,path,tuples=P.tuple_source(seed);rows,cache=P.T.load_cache(seed)
        for epoch in range(2):
            assert tuples[epoch,:,0].tolist()==cache['orders'][epoch]
            for a,p,*neg in tuples[epoch]:
                pool=set(cache['pools'][str(a)]);assert p==cache['positives'][str(a)] and len(set(neg))==4
                assert all(n in pool for n in neg[:2]) and all(n not in pool for n in neg[2:])
                assert all(rows[n]['category']!=rows[a]['category'] and cache['norm'][n]!=cache['norm'][a] for n in neg)
        checks.append({'seed':seed,'tuples':18000,'phase4_tuple_identity':True,'eligibility_distinctness_source_order_positives_anchors':True})
        for condition in P.CONDITIONS:
            config=P.I.protocol('mixed',seed)
            config.update(arm=condition,torch_seed=seed,stage='posthoc_source_weighted_followup',validation_only=True,
                tuple_file=str(path),tuple_file_sha256=P.I.sha256(path),initial_model_state_sha256=initial,
                loss_config={'formula':'weighted_explicit_InfoNCE_logsumexp','weights':cal['weights'][condition],'positive_weight':1.},
                phase5_core_source_hashes=P.core_hashes(),calibration_sha256=P.I.sha256(P.OUT/'calibration.json'),
                online_instrumentation='detached same forward, every optimizer update, actual-anchor weighted')
            nonloss={k:v for k,v in config.items() if k not in ['arm','loss_config']}
            entries.append({'run_id':f'{identifier}_{condition}_s{seed}','condition':condition,'seed':seed,'config':config,
                'config_fingerprint':P.I.fingerprint(config),'non_loss_fingerprint':P.I.fingerprint(nonloss),
                'tuple_content_sha256':old['tuple_content_sha256'],'phase4_hard50_run_id':old['run_id']})
    for s in P.SEEDS:assert len({e['non_loss_fingerprint'] for e in entries if e['seed']==s})==1
    r={'experiment_id':identifier,'created_utc':P.now(),'status':'definitions_frozen_before_outcomes','planned_models':15,
        'conditions':P.CONDITIONS,'runs':entries,'calibration':cal,'initial_model_state_sha256':initial,
        'contrasts':{'C1':['sbcl','vanilla'],'C2':['sbcl','uniform']},'primary_endpoint':'validation_acc1',
        'secondary_endpoints':['acc3','acc5','mrr10','common_unweighted_panels','full_index_margin','geometry','query_intent_subsets','online_signals'],
        'environment':P.I.environment(),'working_source_hashes':P.I.source_hashes(),'core_source_hashes':P.core_hashes(),
        'phase4_registry_sha256':P.I.sha256(P.P4/'EXPERIMENT_REGISTRY.json'),'pre_training_free_disk_bytes':shutil.disk_usage(P.ROOT).free}
    P.save(P.OUT/'preflight_tuple_checks.json',checks);P.save(P.OUT/'EXPERIMENT_REGISTRY.json',r)
    P.save(P.OUT/'protocol_lock.json',{'registry_sha256':P.I.sha256(P.OUT/'EXPERIMENT_REGISTRY.json'),'protocol_sha256':P.I.sha256(P.OUT/'EXPERIMENT_PROTOCOL.md'),
        'calibration_sha256':P.I.sha256(P.OUT/'calibration.json'),'core_source_hashes':P.core_hashes(),'locked_utc':P.now()})
    print(f'FROZEN {identifier},15 models. Weights={cal["weights"]}',flush=True)

if __name__=='__main__':main()
