"""Brief validation-only reconciliation using existing historical diagnostics."""
import pandas as pd
import analysis_shared as A
P=A.P

def main():
    history=P.ROOT/'Phase3_Analysis/tables/m04_validation_query_metrics.csv'
    old=pd.read_csv(history);current=pd.read_csv(P.P4/'tables/per_seed_metrics_diagnostics.csv');records=[]
    for original,condition,torchpolicy in [('random','original_random','s in both'),('lexical','hard100_legacy','s+1 in both'),('lexical','hard100_shared','historical s+1 versus Phase4 s')]:
        for seed in P.SEEDS:
            h=old[old.system==f'{original}_s{seed}'];c=current[(current.condition==condition)&(current.seed==seed)].iloc[0]
            assert len(h)==1003
            records.append({'historical_arm':original,'phase4_condition':condition,'seed':seed,'historical_acc1':float(h.correct.mean()),'phase4_acc1':float(c.top1_acc),
                'phase4_minus_historical_pp':float(100*(c.top1_acc-h.correct.mean())),
                'torch_policy':torchpolicy,'actual_tuple_identity':'exact original sampling tuple identities verified in Phase4 preflight',
                'negative_rng':'unchanged original Random or Lexical stream',
                'remaining_cause':'Historical software/hardware/init/full history insufficiently recorded; causal source of remaining differences unresolved.'})
    A.table('historical_phase4_reconciliation.csv',records)
    metadata=[]
    for arm in ['random','lexical']:
        for seed in P.SEEDS:
            p=P.ROOT/'Original_Artifacts/COMP7607_Experiment_LaTeX/experiment/runs'/f'{arm}_s{seed}'/'training_log.json'
            log=P.read(p);metadata.append({'arm':arm,'seed':seed,'torch_reported':log.get('torch'),'sha256':P.I.sha256(p)})
    P.save(P.OUT/'historical_training_log_metadata.json',metadata)
    lines=['# Targeted historical-to-Phase4 reconciliation','',
        'This reuses existing verified validation metrics and Phase4 tuple checks; it does not reload historical encoders, reopen the full audit or access official test data. Source: Phase3_Analysis/tables/m04_validation_query_metrics.csv, with SHA '+P.I.sha256(history)+'.','',
        '| Mapping | Historical mean Acc1 (%) | Phase4 mean Acc1 (%) | Mean change (pp) |','|---|---:|---:|---:|']
    table=pd.DataFrame(records)
    for (oldarm,c),g in table.groupby(['historical_arm','phase4_condition'],sort=False):lines.append(f'| {oldarm} → {c} | {g.historical_acc1.mean()*100:.6f} | {g.phase4_acc1.mean()*100:.6f} | {g.phase4_minus_historical_pp.mean():+.6f} |')
    lines += ['',
        'Means conceal seed-level differences. Original Random mappings range−.2991 to+.1994pp; original-policy Lexical→Legacy ranges−.6979 to+1.0967pp. All individual values are retained in historical_phase4_reconciliation.csv; these are not exact retraining reproductions.','',
        '- Tuple identity: Phase4 Original Random reproduces original Random and h4 reproduces original Lexical tuples, orders and positives across five seeds/two epochs. Negative RNG streams are unchanged for these mappings. Phase4 Hard50 has original Mixed source pools but a different registered draw sequence; it is not exact historical Mixed reproduction. Phase5 uses exact Phase4 Hard50 files, with no new RNG draws.','',
        '- Torch: Random uses s in both; historical Lexical and Phase4 Legacy use s+1; Phase4 Shared deliberately uses s. Therefore Shared is a policy sensitivity condition rather than exact historical-policy reproduction. Shared seed across different inputs did not imply identical dropout masks in the Phase4 dose experiment. Phase5 inputs/order are identical among all three loss conditions, and preflight verifies logging/RNG invariance.','',
        '- Software/hardware: current independent Python3.12.14,torch2.11+cu128,RTX5060Laptop/BF16 and complete lock are recorded. The ten historical Random/Lexical training logs ALSO report torch2.11.0+cu128 (raw metadata/SHA recorded separately); do not call this a proven Torch upgrade effect. Other historical package/driver/hardware/init chronology is not completely recoverable; inspecting an available legacy environment does not prove it was used. Do not assign residual numerical differences to a particular version or device without evidence.','',
        '- Repairs: original CE/pooling and original settings retained; current weighted-by-anchor accumulation equals original divide-by-number-of-micros when micros are size4, including final effective8. Repairs principally guard checkpoint/resume RNG/counters, atomic publication and evaluation/cache identities. Original resume lacked full RNG/history; whether that affected a particular historical fitted model is not established.','',
        '- Remaining discrepancies above are explicitly unresolved; successful replay of stored checkpoints was an inference verification, not proof of exact historical retraining. Phase5 Vanilla versus Phase4 Hard50 full tensor/loss/ranking comparison is a separate, directly tested reproducibility result in vanilla_phase4_reproduction.json. No residual is silently dismissed as an environment effect.']
    (P.OUT/'REPRODUCIBILITY_RECONCILIATION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':main()
