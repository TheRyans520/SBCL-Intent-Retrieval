"""Evidence-bound Phase6C summaries; no selection, tuning, or new inference."""
import numpy as np
import pandas as pd
import adapter as P

def md(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def write(name,text):P.I.atomic_write(P.OUT/name,lambda p:p.write_text(text,encoding='utf-8'))
def metrics_table(frame,pop):
    rows=[]
    for method in ['frozen']+P.METHODS:
        g=frame[(frame.condition==method)&(frame.population==pop)];values=[]
        for key in ['acc1','acc3','acc5','mrr10']:
            factor=1 if key=='mrr10' else 100;v=g[key]*factor
            values.append(f'{v.mean():.6f}' if method=='frozen' else f'{v.mean():.6f} ± {v.std(ddof=1):.6f}')
        rows.append([P.LABELS[method],*values])
    return md(['Condition','Acc@1 (%)','Acc@3 (%)','Acc@5 (%)','MRR@10'],rows)
def main():
    registry=P.registry();stats=P.read(P.OUT/'STATISTICAL_RESULTS.json');primary=[r for r in stats['comparisons'] if r['scope']=='primary'];val=pd.read_csv(P.OUT/'tables/val_per_seed_metrics.csv');test=pd.read_csv(P.OUT/'tables/test_per_seed_metrics.csv');cross=pd.read_csv(P.OUT/'tables/cross_encoder_effects.csv');online=P.read(P.OUT/'ONLINE_GLOBAL_SUMMARY.json');cal=P.read(P.OUT/'calibration.json');resources=P.read(P.OUT/'RESOURCE_SUMMARY.json');snap=pd.read_csv(P.OUT/'tables/snapshot_mass_per_seed.csv');sampling=pd.read_csv(P.OUT/'tables/cross_encoder_sampling_diagnostics.csv')
    comparisons=md(['ID / contrast','Mean (pp)','Five paired seed differences (pp)','Unadjusted query 95% CI (pp)','Raw p','Holm3 p'],[[r['id']+' '+P.LABELS[r['left']]+' − '+P.LABELS[r['right']],f"{r['mean_difference_pp']:+.6f}",', '.join(f'{s}:{v:+.6f}' for s,v in r['per_seed_differences_pp'].items()),f"[{r['ci95_unadjusted_pp'][0]:+.6f}, {r['ci95_unadjusted_pp'][1]:+.6f}]",f"{r['randomization_p']:.8f}",f"{r['holm_adjusted_p_three_primary']:.8f}"] for r in primary])
    conclusions=[]
    for r in primary:
        direction='positive' if r['mean_difference_pp']>0 else 'negative' if r['mean_difference_pp']<0 else 'zero';status='passes the registered Holm3 .05 threshold' if r['holm_adjusted_p_three_primary']<.05 else 'does not pass the registered Holm3 .05 threshold'
        conclusions.append(f"{r['id']} ({P.LABELS[r['left']]} minus {P.LABELS[r['right']]}) is {direction} ({r['mean_difference_pp']:+.4f} pp), and {status}. All seeds and null/unfavorable results are retained; lack of significance is not equivalence.")
    local=md(['Condition','Hard-panel loss','Hard-panel margin','Random-panel loss','Random-panel margin','Full-index margin'],[[P.LABELS[m],*[f'{g[k].mean():.6f}'+(f' ± {g[k].std(ddof=1):.6f}' if m!='frozen' else '') for k in ['lexical_panel_loss','lexical_panel_margin','random_panel_loss','random_panel_margin','retrieval_margin_mean']]] for m in ['frozen']+P.METHODS for g in [test[(test.condition==m)&(test.population=='duplicate_excluded')]]])
    allocation=md(['Condition','Pooled H/(H+R) (%)','Mean per-tuple H/(H+R) (%)','Mean total negative mass'],[[P.LABELS[r['condition']],f"{100*r['pooled_hard_fraction']:.6f}",f"{100*r['tuple_mean_hard_fraction']:.6f}",f"{r['negative_mass']:.6f}"] for r in online])
    effects=md(['Contrast','MiniLM effect / unadjusted CI (pp)','MPNet effect / unadjusted CI (pp)','MPNet−MiniLM effect (descriptive pp)'],[[r.contrast,f'{r.MiniLM_effect_pp:+.6f} [{r.MiniLM_CI_low_pp:+.6f}, {r.MiniLM_CI_high_pp:+.6f}]',f'{r.MPNet_effect_pp:+.6f} [{r.MPNet_CI_low_pp:+.6f}, {r.MPNet_CI_high_pp:+.6f}]',f'{r.MPNet_minus_MiniLM_effect_pp_descriptive:+.6f}'] for r in cross.itertuples()])
    concordance='\n\n'.join(f"{r.contrast}: {'the point-effect direction agrees across these two encoders' if np.sign(r.MiniLM_effect_pp)==np.sign(r.MPNet_effect_pp) else 'the observed point-effect direction changes across these two encoders'} (MiniLM {r.MiniLM_effect_pp:+.4f} pp; MPNet {r.MPNet_effect_pp:+.4f} pp). This is a descriptive effect comparison, not a formal encoder interaction test; apply the contrast-specific qualifications below." for r in cross.itertuples())
    limits='''Banking77 official test outcomes were used in earlier phases. This is a frozen follow-up on a previously used benchmark, not untouched independent confirmation. All25 final checkpoints were evaluated on validation1003 and test3080 without outcome-based checkpoint/configuration/seed selection. Primary test3073 excludes exactly7 normalized index overlaps; full3080 remains separately reported. Query inference conditions on these five fitted model pairs and does not estimate a population of training seeds. Each draw keeps the five paired outcomes for a query together;10,000 sign/randomization and10,000 percentile-bootstrap draws use the historical interleaved RNG7607 procedure, with Holm correction across exactly the three primary Acc@1 contrasts. CIs are unadjusted. Other metrics, full-test contrasts and SBCL−Random are descriptive.

Historical MiniLM test C1 uses Lexical Torch s+1 versus Random s; current MPNet uses Torch s for every condition. Exact sampling tuples are reused, but this policy difference limits direct C1 effect comparison. Shared-seed MiniLM Phase4 Lexical validation exists and is reported separately, with no new MiniLM test run. Historical initialization/environment history is partially recorded, and some historical-to-Phase4 seed-level reproduction differences remain unresolved; no assumed Torch-upgrade cause is assigned. C2/C3 reuse identical Phase5 tuples and shared Torch s across encoders. Historical original Mixed RNG differs from Phase4/5 Hard50; the relevant Phase6 Phase5 controls are used. MiniLM C2/C3 p-values belong to its original Holm2 family; historical C1 overlap-excluded p is unadjusted secondary, whereas MPNet uses Holm3. Do not compare p-value magnitudes as encoder interaction evidence.

This is a fixed-protocol robustness study, not optimal encoder tuning. Encoder changes include pretrained representations, tokenizer, architecture/parameterization and optimization behavior. Cross-encoder effect differences are descriptive; no unregistered interaction test or architecture-only causal attribution is made. Lexical cosine and intent diversity are diagnostics, not proof of false negatives or causal mediators. A better diagnostic panel or margin does not by itself establish better full-index retrieval. Calibration constrains the frozen FP32 initialization, not online BF16/dropout trajectories. Source probabilities/logit derivatives are not parameter-gradient fractions. Human scientific and figure review remains pending; no human false-negative annotations were created.'''
    body=f'''# Phase6C — MPNet cross-encoder robustness

Registered experiment `{registry['experiment_id']}`; all25 registered full fits and26 systems per evaluation split complete. No Adaptive SBCL, tuning, extra datasets, slides or final coursework report. Fixed SBCL remains the established source-reweighting method; this experiment bounds its robustness.

Scientific protocol, training core and calibration were frozen before full fitting. Downstream outcome wrappers were finalized and separately byte-pinned in `ANALYSIS_IMPLEMENTATION.json` before any new validation/test outcome; this is not a claim that all reporting code existed before fitting.

One post-outcome namespace repair supplied the missing `WORK` path attribute used by the inherited statistics function to record its source hash. The initial attempt failed before committing statistical results. Original source, original implementation lock, failure log and exact amendment are retained in `source_amendments/` and `logs/analysis_first_attempt.log`; no arithmetic, draws, contrasts, calibration, training or predictions changed. Analysis was rerun with the same fixed RNG procedure; no fit or model evaluation was repeated. Pandas emitted mixed-type warnings for boolean fields with missing Frozen-only values; all77000 nonmissing trained-system flags were verified as booleans, and TF-IDF subset supports are independently checked at release.

The first release attempt passed4 checks and failed an overly broad numeric assertion on optional, unrecorded trained-validation margin SD/quantile union-table cells. The test now explicitly verifies the allowed optional missingness and separately requires every requested metric to be complete; no outcome/table values were changed. Full trained-validation margin distributions remain in the raw diagnostic table. Original test source and failure XML/log are preserved; final release status is recorded separately in release_verification.json.

## Registered primary test evidence

{chr(10).join(conclusions)}

{metrics_table(test,'duplicate_excluded')}

Five fitted seeds13,29,43,71,101; ± denotes sample SD across seeds, not a CI. Frozen MPNet is one pretrained system, with no fabricated seed SD.

{comparisons}

## Cross-encoder effects

{effects}

{concordance}

Read qualifications in `CROSS_ENCODER_EVIDENCE_MATRIX.md` and `tables/cross_encoder_effects.csv`; effects, rather than absolute encoder scores, answer the robustness question.

## Validation1003 (all outcomes retained)

{metrics_table(val,'validation_all1003')}

## Full test3080 (secondary)

{metrics_table(test,'all_test')}

## Common unweighted test panels and full-index margin (primary3073)

{local}

Exactly the existing Phase6 panel tuples; loss is unweighted explicit one-positive/four-negative InfoNCE at .05, and panel margin is positive minus maximum negative cosine. Full-index margin compares best relevant versus best nonrelevant among9000 documents. Per-seed values, sample SDs and every retrieval metric are in the aggregate/per-seed CSVs. These distinct scopes must not be conflated.

## Actual optimized-forward allocation

{allocation}

Pooled fraction divides summed hard probability by summed total negative probability across actual optimized anchors. Per-tuple fraction averages individual ratios; these estimators differ. Pure Random has no hard source and pure Lexical has no random source; absent-source cosine zeros in raw logs are N/A. Epoch/last100 scopes and50-update bins are retained. Fixed calibration was50% pooled hard fraction and Uniform/SBCL mean negative mass {cal['diagnostics']['sbcl']['negative_mass_mean']:.12f}; online drift is reported, not corrected through tuning. See `MODEL_PROVENANCE_AND_CALIBRATION.md`.

## Protocol, resources and preservation

Pinned `{P.PROV['repository']}` revision `{P.PROV['revision']}`;109486464 encoder parameters,768-dimensional attention-mask mean pooling and L2 normalization. Four explicit negatives/one positive, tau.05, AdamW lr2e-5, betas(.9,.999), eps1e-8, weight decay.01, two epochs1126updates, effective16/micro4, maxlen64, BF16 training/FP32 evaluation, final checkpoint. Exact old Phase4/5 anchor/positive/negative sequences are reused; C/D/E are tuple-identical with shared initialization/Torch s.

Training-loop total {resources['training_loop_seconds']:.3f}s ({resources['training_loop_seconds']/60:.3f}min), full attempts {resources['attempt_seconds']:.3f}s; {resources['optimizer_updates']} optimizer updates. Peak allocated/reserved {resources['peak_allocated_GiB']:.3f}/{resources['peak_reserved_GiB']:.3f}GiB. The first retained full fit took {resources['first_full_run']['training_seconds']:.3f}s; its projection was a benchmark estimate, not the measured25-run total. GPU smoke6 disposable updates is separate. The25 trained-system validation/test evaluation records total {resources['validation_seconds']:.3f}/{resources['test_seconds']:.3f}s; Frozen baseline validation/test records separately take {P.read(P.ASSETS/'frozen/val_manifest.json')['seconds']:.3f}/{P.read(P.ASSETS/'frozen/test_manifest.json')['seconds']:.3f}s. These timings exclude initial calibration/panel preparation and do not equal whole-phase elapsed time; training timing includes instrumentation/checkpoint writes, not isolated kernels.

D-drive capacity was material (~5.26GB free). Large model/checkpoint/resume/embedding artifacts use the approved independent `{P.ASSETS}` store; small scientific outputs stay here. No registered budget was changed and all old100 completed fit executions, caches, environments and outcomes remain preserved.25new fits bring completed full-fit executions to125, including historical repeated controls, not125 novel methods. Only one final checkpoint and epoch-boundary resumable state per run are stored, with existing audited atomic-write behavior; no full rankings are saved. The review ZIP excludes large arrays/checkpoints.

## Limits and accountability

{limits}

AI/workflow disclosure: Codex assisted local implementation, execution, evidence checking and drafting. Scientific-writing/scientific-visualization workflow reference: [Kassis et al.,2026, Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065); this is a workflow citation, not mechanism evidence. Accountable human authors must verify claims and approve any later presentation/manuscript. This is a technical phase summary, not the final coursework report.
'''
    write('PHASE6C_SUMMARY.md',body)
    caltable=md(['Condition','Full precision [hard, random]','Initial pooled hard fraction','Initial tuple mean fraction','Initial mean negative mass'],[[P.LABELS[m],repr(cal['weights'][m]),repr(cal['diagnostics'][m]['hard_fraction_pooled']),repr(cal['diagnostics'][m]['hard_fraction_per_tuple_mean']),repr(cal['diagnostics'][m]['negative_mass_mean'])] for m in ['vanilla','uniform','sbcl']])
    drift=[]
    for m in ['vanilla','uniform','sbcl']:
        for s,g in snap[snap.condition==m].groupby('snapshot'):
            drift.append([P.LABELS[m],s,f'{100*g.hard_mass_fraction_pooled.mean():.6f} ± {100*g.hard_mass_fraction_pooled.std(ddof=1):.6f}',f'{g.negative_mass_mean.mean():.6f} ± {g.negative_mass_mean.std(ddof=1):.6f}'])
    write('MODEL_PROVENANCE_AND_CALIBRATION.md',f'''# MPNet provenance and training-only calibration

Repository `{P.PROV['repository']}`, exact revision `{P.PROV['revision']}`. Pinned [model card]({P.PROV['model_card']}); declared Apache2.0. The pinned repository has no LICENSE file; `UPSTREAM_DECLARED_APACHE-2.0.txt` is explicitly named standard Apache text, not claimed to be a repository file. All config/tokenizer/vocabulary/pooling/model-card/weight byte sizes and SHA256 hashes are in MODEL_PROVENANCE.json. Weight437971872bytes SHA256 `{P.PROV['weight_remote_lfs_sha256']}`. AutoModel loads MPNetModel with109486464parameters, hidden768/12layers/12heads, no missing/unexpected/mismatched keys. Legacy config architecture text MPNetForMaskedLM does not mean we train an MLM head. Tokenizer assets are exact pinned files; maximum length64 overrides the model card's default384 per registered protocol. Standard mask mean followed by L2 normalization is checked against a manual reference and padding invariance; no384D assumption survives cache validation.

The frozen training-index FP32 embeddings and90000 exact Phase5 mixed tuples (5seeds×2epochs×9000) feed the unchanged Phase5 calibration root. Sum wh+wr=2; solve pooled hard probability share=.5. Uniform solves the same initialization mean total negative mass as Fixed SBCL. All computations/root weights are float64; files frozen before outcomes. No MiniLM numeric weight is reused; no test/validation selection. Training/calibration subprocess audit hooks deny official test and prior test outcomes.

{caltable}

Hard-share residual {cal['hard_fraction_residual']:.3g}; Uniform mass residual {cal['uniform_negative_mass_residual']:.3g}. Calibration source/tuple/content/initial-state/embedding/logit hashes are in calibration.json. Initialization model state `{cal['initial_model_state_sha256']}`. The exact initial cosines and root were independently reconstructed during preflight.

## Calibration drift

{md(['Condition','Snapshot','Pooled hard fraction (%) mean±seedSD','Mean negative mass mean±seedSD'],drift)}

Snapshots use fixed eval-mode FP32 initial/final index embeddings and registered training tuples, rather than observed optimized forwards. Actual BF16/dropout allocation is separate:

{allocation}

The50% initial constraint is not an online target; differences can involve representation change, training/eval mode, BF16/dropout and aggregation. Uniform only matches initialization mean mass, not later dynamics or each tuple. Mean cosine logit gap is a proxy, not an exact source log-sum-exp gap. Source probability allocation is not parameter-gradient contribution. No adaptive correction is introduced.
''')
    samp=md(['Encoder','Sampling','Mean frozen negative cosine','Intent entropy / log76','Effective intents'],[[enc,P.LABELS[m],f'{g.negative_cosine_mean.mean():.6f}',f'{g.normalized_intent_entropy_macro.mean():.6f}',f'{g.effective_intents_macro.mean():.4f}'] for (enc,m),g in sampling.groupby(['encoder','sampling'])])
    write('CROSS_ENCODER_EVIDENCE_MATRIX.md',f'''# Cross-encoder evidence matrix

{effects}

{concordance}

{md(['Contrast','MPNet Holm3 p','MiniLM p and original scope','Interpretive boundary'],[[r.contrast,f'{r.MPNet_Holm3_p:.8f}',f'{r.MiniLM_p:.8f}; {r.MiniLM_p_scope}',r.qualification] for r in cross.itertuples()])}

The CSV retains exact numerical estimates and source-specific families. MiniLM C1 is the independently audited historical overlap-excluded result; C2/C3 are Phase6 Fixed−Vanilla/Uniform on the same primary3073 queries. P-values and CIs are copied from those preserved analyses, not silently recomputed under a new family. Shared-seed MiniLM Lexical validation context is separately stored in `minilm_shared_seed_validation_context.csv`. Absolute performance and cross-dataset Phase6A results are not substitutes for this cross-encoder effect question.

## Same tuple sets, encoder-specific frozen hardness

{samp}

Diversity is identical across encoders by construction because the same sampled labels/tuples are used; frozen semantic hardness depends on representations. MiniLM hardness here is recomputed on the exact reused Phase4/5 tuples, rather than historical Mixed RNG tuples. Per-seed/content hashes retained. These diagnostics do not isolate mediation or prove mislabeled/false negatives.

## Boundaries

{limits}
''')
    sources=['EXPERIMENT_REGISTRY.json','protocol_lock.json','ANALYSIS_IMPLEMENTATION.json','MODEL_PROVENANCE.json','calibration.json','STATISTICAL_RESULTS.json','RESOURCE_SUMMARY.json','ONLINE_GLOBAL_SUMMARY.json','SAMPLING_REFERENCE_PROVENANCE.json','tables/test_per_seed_metrics.csv','tables/test_aggregate_metrics.csv','tables/val_per_seed_metrics.csv','tables/cross_encoder_effects.csv','tables/cross_encoder_sampling_diagnostics.csv','tables/snapshot_mass_per_seed.csv']
    P.save(P.OUT/'scientific_evidence_manifest.json',{'generated_utc':P.now(),'authoritative_sources':{n:P.I.sha256(P.OUT/n) for n in sources},'documents':['PHASE6C_SUMMARY.md','MODEL_PROVENANCE_AND_CALIBRATION.md','CROSS_ENCODER_EVIDENCE_MATRIX.md'],'machine_verified':True,'human_verifier':None,'human_scientific_approval':'pending','claim_mapping':{'metrics':'tables/*per_seed_metrics.csv + aggregate_metrics.csv','primary_contrasts':'STATISTICAL_RESULTS.json','encoder_effects':'tables/cross_encoder_effects.csv','calibration':'calibration.json + tables/snapshot_mass_per_seed.csv','allocation':'ONLINE_GLOBAL_SUMMARY.json + tables/online_scopes_per_seed.csv','resources':'RESOURCE_SUMMARY.json','provenance':'MODEL_PROVENANCE.json + model_loading_check.json'}})
    print('EVIDENCE SUMMARIES WRITTEN',flush=True)
if __name__=='__main__':main()
