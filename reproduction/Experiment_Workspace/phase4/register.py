"""Declare and freeze the matrix before any new model evaluation."""
from pathlib import Path
import shutil
import uuid
import numpy as np
import phase4_shared as P
from samplers import all_seed

PROTOCOL='''# Phase4 registered controlled follow-up protocol

Registered locally before new validation outcomes, motivated post hoc by Phase3. Not an external preregistration and not an untouched validation holdout. Official test access is prohibited by the runtime audit hook. No diversity-aware training or Phase5 improvement is authorized here.

## Fixed protocol

Original index9000/validation1003, split7607; local pinned all-MiniLM-L6-v2 revision1110a243fdf4706b3f48f1d95db1a4f5529b4d41 and tokenizer; attention-mask mean pooling/L2; maxlen64; fixed original anchor orders and positives; exactly4 distinct different-intent non-copy negatives; InfoNCE without in-batch negatives; tau.05; AdamW lr2e-5, betas(.9,.999), weight_decay.01; effective16/micro4; BF16 training, FP32 inference; two epochs/1126 updates; final epoch only; five paired seeds13,29,43,71,101. No schedule, early stopping or configuration selection.

## Six cells, 30 fitted models

Original Random: unchanged original eligible pool and RNG s+2000000+epoch, Torch s.
Restricted Random h0 / Hard25 h1 / Hard50 h2 / Hard100-Shared h4: hard pool original eligible top20; random source other eligible rows minus ENTIRE top20, including h0; Torch s.
Hard100-Legacy: EXACT h4 tuples/order/positives of Shared, Torch s+1; all non-Torch training fields identical.

Candidate ordering: original cache other_rows follows original training row order; top20 follows rounded12 TFIDF ranking and training-row ties. For every anchor in original epoch order, generate hard4 with the ORIGINAL lexical Random(s+2000000+100+epoch).sample(pool,4). Independently generate restricted4 via original rejection-without-replacement routine, ordered other_rows, Random(s+3000000+epoch). All h use [hard4[:h],restricted4[:4-h]], hard first. These are ordered prefixes of uniform partial permutations, with both sources generated for every anchor regardless of h. Thus h4 preserves the whole original lexical sequence and lower doses are nested replacements. h0 is NOT original Random. Hard50 has the historical Mixed candidate pools but different RNG/tuples; exact equality is explicitly checked, never assumed.

Optional h3 is implemented and tested but NOT scheduled in this registry: prioritize the complete30-model core and reserve no optional-run budget in this phase. This decision is made before new training outcomes and will not be changed based on favorable accuracy.

Shared initial Torch seed does not imply identical dropout masks on different token sequences. Original arm-code policy remains available as Hard100-Legacy. All new controls are fitted on the same current GPU/software; no historical fitted model is double-counted or reused as a new control.

## Prespecified contrasts and inference

C1 primary dose: Hard25 minus Restricted Random, validationAcc1. C2 source pool: Restricted minus Original Random. C3 Torch policy: Hard100-Shared minus Hard100-Legacy. Report all five seed differences/mean/sampleSD and query-paired percentileCI. Use default_rng7607,10000 sign draws interleaved with10000 query-bootstrap draws in batches1000, retaining all five seed outcomes together per query. Unadjusted two-sided p and Holm-adjusted p for the three-contrast family at.05. CIs are unadjusted conditional query intervals, not seed-population or familywise intervals. Nonsignificance is not equivalence.

Secondary: MRR10,Acc3/5, exact same Phase3 common random/hard panel IDs, native384D geometry, full-index margins, paired query wins/losses, negative diversity and initial/final source mass. Report mean per-tuple fractions and ratios of pooled masses separately. Other dose contrasts/curve are descriptive, no smoothed interpolation or best-seed selection. Snapshots are not observed optimizer gradients.

## Completion and storage

Unique run IDs and immutable config fingerprints; Phase2 atomic checkpoints/complete-epoch resume including optimizer/counters/losses/counts/Python+NumPy+TorchCPU/CUDA RNG; reject unsupported legacy state. Completion requires finite1126 losses/updates,72000 negatives, assertions before final publication, artifact SHA and final validation evidence. Keep every failed attempt and resumed state. Separate RUN_STATUS.json changes state; registry/protocol definitions do not change. Store final weights, resume checkpoint, compact log, validation top10 and fingerprinted index/val embeddings; no full-ranking duplicates. A25-update discarded benchmark precedes full training; first completed full model calibrates timing/storage, without changing protocol.

## Diversity feasibility only

Original lexical tuples for all5 seeds/2epochs. Shared training-only hardness bins are Frozen-cosine deciles from the Phase3 fixed200000 training reference pairs. Exact four-bin-count match, same20 candidate pool, four distinct eligible rows. Among bin-matched combinations choose maximum distinct labels, then minimum sorted-semantic L1 discrepancy, then minimum sorted-TFIDF L1 discrepancy, then original candidate-order tie. Intervene only if diversity strictly improves; otherwise exact baseline tuple fallback. No diversity training.

Report all/changed-only mean/SD/quantile/Wasserstein changes, fallback and all77-intent coverage. Call the result continuously hardness-matched only if both all and changed subsets satisfy: frozen cosine |mean change|<=.005 and W1<=.005; TFIDF |mean change|<=.005 and W1<=.01. These are predeclared diagnostic tolerances, not universal equivalence margins. Exact bins alone are not sufficient. Failure is reported rather than tuning bins after outcomes.
'''

def main():
    P.OUT.mkdir(exist_ok=True)
    if (P.OUT/'EXPERIMENT_REGISTRY.json').exists():P.registry();print('Existing locked registry retained.');return
    for name in ['tuples','logs','tables','figures','runs','local']:(P.OUT/name).mkdir(exist_ok=True)
    (P.OUT/'EXPERIMENT_PROTOCOL.md').write_text(PROTOCOL,encoding='utf-8')
    checks=[];tuple_meta={}
    for seed in P.SEEDS:
        arrays,comparisons=all_seed(seed);checks.extend(comparisons)
        rows,cache=P.T.load_cache(seed);index,_=P.C.get_split(rows)
        mixed_equal=0
        for epoch in range(2):
            original,_=P.T.build_epoch_tuples(rows,index,seed,'mixed',epoch,cache)
            reference=np.array([[a,p,*n] for a,p,n in original],dtype=np.int32)
            mixed_equal+=int(np.all(reference==arrays['h2'][epoch],axis=1).sum())
        checks.append({'seed':seed,'comparison':'Hard50 vs historical Mixed','identical_tuple_count':mixed_equal,'total':18000,'claim':'pool definitions same; tuple/RNG sequence NOT claimed identical'})
        for key,array in arrays.items():
            p=P.tuples_path(seed,key);np.savez_compressed(p,tuples=array)
            tuple_meta[f'{key}/{seed}']={'path':str(p),'file_sha256':P.I.sha256(p),'content_sha256':P.arrays_digest(array),'shape':list(array.shape)}
        print(f'Preflight tuple generation seed{seed}: original/lexical identity and all h eligibility passed',flush=True)
    identifier='P4-'+uuid.uuid4().hex[:12];entries=[]
    for seed in P.SEEDS:
        for condition,spec in P.CONDITIONS.items():
            config=P.run_config(condition,seed,P.tuples_path(seed,spec['tuple_key']))
            run_id=f'{identifier}_{condition}_s{seed}'
            no_torch={k:v for k,v in config.items() if k not in ['arm','torch_seed','sampling_policy']}
            no_torch['sampling_policy']={'h':spec['h'],'tuple_key':spec['tuple_key']}
            entries.append({'run_id':run_id,'condition':condition,'seed':seed,'config':config,
                'config_fingerprint':P.I.fingerprint(config),'non_torch_training_fingerprint':P.I.fingerprint(no_torch),
                'tuple_content_sha256':tuple_meta[f'{spec["tuple_key"]}/{seed}']['content_sha256'],
                'completion_rule':'1126 finite losses/updates +72000 negative counts+atomic final/manifest+validation artifact hashes'})
    for seed in P.SEEDS:
        a=next(e for e in entries if e['seed']==seed and e['condition']=='hard100_shared');b=next(e for e in entries if e['seed']==seed and e['condition']=='hard100_legacy')
        assert a['tuple_content_sha256']==b['tuple_content_sha256'] and a['non_torch_training_fingerprint']==b['non_torch_training_fingerprint']
    registry={'experiment_id':identifier,'created_utc':P.now(),'status':'definitions_frozen_before_outcomes','posthoc':True,
        'conditions':P.CONDITIONS,'runs':entries,'planned_models':30,'optional_h3':'implemented/tested but excluded before outcomes',
        'contrasts':{'C1':['hard25','restricted_random'],'C2':['restricted_random','original_random'],'C3':['hard100_shared','hard100_legacy']},
        'primary_endpoint':'validation_acc1','secondary_endpoints':['mrr10','acc3','acc5','common_panel_loss_margin','retrieval_margin','query_win_loss','source_mass','geometry','negative_diversity'],
        'tuple_cache_metadata':tuple_meta,'pre_training_free_disk_bytes':shutil.disk_usage(P.ROOT).free,
        'environment':P.I.environment(),'working_source_hashes':P.I.source_hashes(),'core_source_hashes':P.core_hashes()}
    P.save(P.OUT/'preflight_tuple_checks.json',checks);P.save(P.OUT/'EXPERIMENT_REGISTRY.json',registry)
    P.save(P.OUT/'protocol_lock.json',{'registry_sha256':P.I.sha256(P.OUT/'EXPERIMENT_REGISTRY.json'),'protocol_sha256':P.I.sha256(P.OUT/'EXPERIMENT_PROTOCOL.md'),'core_source_hashes':P.core_hashes(),'locked_utc':P.now()})
    print(f'FROZEN registry {identifier}:30 planned models, no validation outcomes yet.',flush=True)

if __name__=='__main__':main()
