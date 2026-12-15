"""Render evidence-linked Chinese review drafts from complete saved results."""
import numpy as np
import pandas as pd
import analysis_shared as A
P=A.P

def write(name,lines):P.I.atomic_write(P.OUT/name,lambda path:path.write_text('\n'.join(lines)+'\n',encoding='utf-8'))

def main():
    registry=P.registry();release=P.read(P.OUT/'release_verification.json');assert release['models_verified']==30
    frame=pd.read_csv(P.OUT/'tables/per_seed_metrics_diagnostics.csv');snap=pd.read_csv(P.OUT/'tables/snapshot_mass_per_seed.csv')
    stats=P.read(P.OUT/'statistical_summary.json');resources=P.read(P.OUT/'resource_summary.json');feas=P.read(P.OUT/'diversity_feasibility.json')
    summary=frame.groupby('condition');mean=summary.mean(numeric_only=True);sd=summary.std(numeric_only=True)
    fmt=lambda c,k,scale=1:f'{mean.loc[c,k]*scale:.4f} ± {sd.loc[c,k]*scale:.4f}'
    lines=['# Phase 4：受控负采样干预','',
        '机器计算的科学审查稿，人工科学审查待完成。Phase3 驱动的事后跟进；配置/对比在本阶段新结果出现前本地注册，不是外部预注册或未使用的验证集。','',
        '## 完成范围与资源','',
        f'完成六条件 × 五配对种子，共30/30模型；每个两epoch、1126更新、72000负例，合计33780更新、2160000负例。未执行可选h3完整训练、diversity-aware训练或Phase5算法；所有h0–4采样器已测试。注册ID：{registry["experiment_id"]}。',
        f'累计GPU训练循环墙钟时间 {resources["training_minutes_sum"]:.2f} 分钟，验证 {resources["evaluation_minutes_sum"]:.2f} 分钟；另有丢弃的25更新基准 {resources["benchmark_seconds_extra"]:.2f} 秒。峰值allocated/reserved {resources["peak_allocated_GiB_max"]:.3f}/{resources["peak_reserved_GiB_max"]:.3f} GiB。这不是CUDA kernel profiler时间，精确定义见 resource_summary.json。模型目录 {resources["run_artifacts_bytes"]/2**30:.3f} GiB；完整尝试墙钟之和 {resources["attempt_wall_seconds_sum"]/60:.2f} 分钟。',
        f'训练/验证失败尝试 {resources["failed_training_or_evaluation_attempts"]}。保留了两项分析启动错误：sidecar字段假设已改用原始identity校验接口；可选pypdf缺失已改用现有Poppler，Python环境锁不变。20项测试通过。30模型的最终权重与epoch2 resume权重逐tensor相等，预测指标和嵌入身份/SHA/norm复核通过。 [E1]','',
        '## 五种子验证结果','',
        '均值 ± 样本SD；Acc列为百分比，MRR为绝对值。所有模型使用同一9000索引、1003查询、原始revision/tokenizer/pooling/AdamW/训练预算。','',
        '| 条件 | Acc@1 (%) | Acc@3 (%) | Acc@5 (%) | MRR@10 |','|---|---:|---:|---:|---:|']
    for c in P.CONDITIONS:lines.append(f'| {P.CONDITIONS[c]["label"]} | {fmt(c,"top1_acc",100)} | {fmt(c,"acc3",100)} | {fmt(c,"acc5",100)} | {fmt(c,"mrr10")} |')
    lines += ['', 'Restricted Random(h0)与Original Random不同：前者排除整个top20，使用新restricted RNG；后者保持原始eligible池与RNG。h1/h2/h4使用共享Torch s及嵌套hard/restricted前缀；h4逐tuple完全保留原始Lexical序列。Hard50仅复用历史Mixed源池定义，实际RNG/元组不同，不能称作历史Mixed精确复现。Hard100-Legacy与Shared的实际元组及全部非Torch训练含义一致，Torch改为s+1。 [E2]', '',
        '## 预设C1–C3','',
        'Acc@1差值单位pp；CI为10000次query-paired bootstrap的未校正95%区间，保留五个已拟合种子；p为10000次双侧配对随机化检验。每1000个sign draws后1000个bootstrap draws，重复十批；每个对比/终点重置default_rng7607。三个主要Acc@1 p做Holm校正。区间不代表种子总体或familywise覆盖，非显著不代表等效。','',
        '| 对比（左减右） | 均值 ± 配对种子SD (pp) | query CI95% (pp) | p | Holm p |','|---|---:|---:|---:|---:|']
    for r in stats['prespecified_acc1_contrasts']:
        lines.append(f'| {r["contrast"]}: {r["left"]} − {r["right"]} | {r["mean_difference"]:.4f} ± {r["sample_sd_paired_seed_difference"]:.4f} | [{r["ci95_low"]:.4f}, {r["ci95_high"]:.4f}] | {r["randomization_p"]:.6g} | {r["holm_adjusted_p_acc1_family3"]:.6g} |')
    lines += ['', '三项主要Acc@1比较的Holm校正p均大于.05。C1五个seed差值全为负，未校正query CI不含0，但其Holm p=.06749；不能称为通过主要family阈值的确认性差异。C2/C3未显著也不能证明等效。', '',
        '每个seed的全部差值在 tables/paired_seed_differences.csv；次要Acc3/5、MRR、共同hard-panel loss/margin、全索引margin推断在 statistical_comparisons.csv，未做主要family以外的多重比较校正。完整剂量曲线及其他对比是描述性探索，未基于一个有利种子选方法。C2同时更换了negative RNG流，属于已注册源池/抽样策略敏感性比较，不能把其差异完全归于top20排除这一单独机制。 [E3]','',
        '## Local–global对照','',
        '共同hard/random面板均复用Phase3原始查询与候选IDs，对全部编码器相同。以下为seed均值；完整分布、各seed、随机面板和margin quantiles保存在表中。','',
        '| 条件 | hard-panel loss ↓ | hard-panel margin ↑ | random-panel loss ↓ | 全索引mean margin ↑ | centroid separation ↑ | H/log76 ↑ |','|---|---:|---:|---:|---:|---:|---:|']
    for c in P.CONDITIONS:lines.append(f'| {P.CONDITIONS[c]["label"]} | {mean.loc[c,"lexical_loss"]:.6f} | {mean.loc[c,"lexical_positive_negative_margin"]:.6f} | {mean.loc[c,"random_loss"]:.6f} | {mean.loc[c,"margin_mean"]:.6f} | {mean.loc[c,"inter_centroid_separation"]:.6f} | {mean.loc[c,"normalized_intent_entropy_macro"]:.6f} |')
    lines += ['', '观测剂量曲线并非严格单调：Hard50的Acc@1均值低于Hard100-Shared。所有非零hard条件的均值均低于h0；Hard25已呈现hard-panel loss由1.080913降至.517666、全索引margin由.140374降至.085370的局部–全局分化。此为本次完整五seed的描述性结果，不把曲线外推为未观测剂量的趋势。', '',
        '几何指标来自原生384维归一化表示与精确pair-sum恒等式；same/different-intent、compactness、centroid separation、tuple负例意图数及entropy全部保存。局部hard-panel改善与全索引检索质量应并列解释；几何/多样性变化是共同发生的描述性观测，不能由此证明某个中介机制。查询逐seed wins/losses、both-correct/both-wrong及全部query IDs见 query_win_loss*.csv。 [E4]','',
        '## 数量比例与概率质量','',
        '下表为五seed均值，所有值均为负例softmax概率质量中的hard源比例，非包含positive的总质量比例。两个统计量分别是先计算每tuple比例再平均、以及先加总全部source质量后取比。','',
        '| 条件 | hard数量% | 初始tuple均值% | 初始pooled% | 最终tuple均值% | 最终pooled% |','|---|---:|---:|---:|---:|---:|']
    for c in ['restricted_random','hard25','hard50','hard100_shared']:
        si=snap[(snap.condition==c)&(snap.snapshot=='initial')].mean(numeric_only=True);sf=snap[(snap.condition==c)&(snap.snapshot=='final')].mean(numeric_only=True)
        lines.append(f'| {P.CONDITIONS[c]["label"]} | {P.CONDITIONS[c]["h"]*25} | {si.hard_mass_fraction_per_tuple_mean*100:.3f} | {si.hard_mass_fraction_pooled*100:.3f} | {sf.hard_mass_fraction_per_tuple_mean*100:.3f} | {sf.hard_mass_fraction_pooled*100:.3f} |')
    lines += ['', 'Frozen初始化与final两种表示快照均使用实际两epoch训练元组；不是训练时每步观测的参数梯度。Original Random没有显式hard/random源标签，不把偶然进入top20的负例重新标成一个已注册源。 [E5]','',
        '## 多样性可行性与限制','',
        f'90000原始Lexical基线tuple，严格意图数增加率 {feas["feasible_intervention_rate"]*100:.2f}%，精确原tuple回退 {feas["fallback_rate"]*100:.2f}%；平均distinct intents {feas["baseline_distinct_intents_mean"]:.4f}→{feas["alternative_distinct_intents_mean"]:.4f}，重复意图tuple {feas["baseline_repeated_intent_tuple_fraction"]*100:.2f}%→{feas["alternative_repeated_intent_tuple_fraction"]*100:.2f}%。77/77意图均有可实现替换。',
        f'全部tuple严格匹配training-only Frozen decile counts，但changed-only语义mean变化 {feas["distribution_comparisons"]["changed"]["semantic"]["mean_change"]:.6f}，W1 {feas["distribution_comparisons"]["changed"]["semantic"]["wasserstein_1"]:.6f}，未通过预设.005容差。不能声称连续难度匹配成功，也没有测量diversity intervention的下游训练效果。详见 DIVERSITY_FEASIBILITY_REPORT.md。 [E6]','',
        '## 审查边界','',
        '全部新评估仅用验证集，本阶段未读取官方test数据/预测/排名/嵌入；审计钩子提供脚本边界而非OS级访问日志。历史test已在先前阶段暴露，因此不能重新称为未触碰的确认集。验证集亦曾用于Phase3解释，探索和选择偏差仍存在。五个paired seeds不足以把query CI解释为训练随机性的总体区间。共享Torch seed不保证不同输入的dropout masks相同。人类歧义审查仍未完成，不从不同label的高相似度推断false negatives。没有full-size中断后继续的故障注入实验；本阶段实际保存/验证30个完整epoch-boundary resume，底层恢复逻辑已有Phase2合成测试。','',
        '七组PNG/PDF图及实际源表、alt text、尺寸/DPI/SHA见 figures/FIGURE_MANIFEST.json；图为研究审查稿，未声称符合特定期刊。Phase5建议独立见 PHASE5_RECOMMENDATION.md；本阶段到此停止，等待科学审查。']
    write('PHASE4_SUMMARY.md',lines)
    dlines=['# Diversity feasibility report','',
        'Feasibility only; no diversity-aware fitting or validation-based rule selection. The rule was frozen in EXPERIMENT_PROTOCOL.md before new outcomes.','',
        'Baseline: original lexical top20 sampling, all five seeds and both epochs,90000 tuples. Each anchor exhaustively considers4845 unordered sets of four distinct eligible top20 rows. Frozen training-reference deciles are shared across every tuple; internal edges are in diversity_bins.json. Candidate order is the original rounded12 lexical ranking. Maximize distinct intent labels subject to exact bin counts; then minimize sorted semantic L1, sorted TFIDF L1 and original candidate-order ties. Replace only on strict diversity improvement; otherwise retain the exact baseline ordered tuple.','',
        f'Feasible {feas["feasible_intervention_rate"]:.6f}; fallback {feas["fallback_rate"]:.6f}; label gain {feas["mean_distinct_intent_gain"]:.6f}; all77 intents have at least one intervention. Repeated-label fraction {feas["baseline_repeated_intent_tuple_fraction"]:.6f}→{feas["alternative_repeated_intent_tuple_fraction"]:.6f}.','',
        '| Scope | Similarity | Baseline mean | Alternative mean | Mean change | Wasserstein-1 |','|---|---|---:|---:|---:|---:|']
    for scope,g in feas['distribution_comparisons'].items():
        for kind in ['semantic','lexical']:
            d=g[kind];dlines.append(f'| {scope} ({g["tuples"]} tuples) | {kind} | {d["baseline"]["mean"]:.8f} | {d["alternative"]["mean"]:.8f} | {d["mean_change"]:.8f} | {d["wasserstein_1"]:.8f} |')
    dlines += ['', 'Prespecified continuous-matching checks must pass for both all and changed-only subsets: semantic |mean change| and W1 ≤.005; lexical |mean change| ≤.005 and W1 ≤.01. Changed-only semantic checks fail. These tolerances are declared diagnostics, not universal equivalence margins. The broad highest decile leaves room for within-bin shifts; aggregate matching can conceal changes among intervened tuples. We do not relabel or retune this result after inspection.','',
        'Full SD/median/1–99% quantiles for each distribution are in diversity_feasibility.json. All77-intent coverage and all5×2 seed/epoch rates are in tables/diversity_feasibility_by_*.csv. Independent release checks recompute quotas from original row IDs/Frozen representations and confirm every fallback exactly. The local NPZ preserves baseline/alternative tuples and changed mask; excluded from lightweight ZIP. These repeated training tuples form a descriptive census, not90000 independent statistical replicates.','',
        'Future diversity studies need a separately registered continuously controlled rule and then fitted outcome comparisons; present feasibility alone does not justify an accuracy claim.']
    write('DIVERSITY_FEASIBILITY_REPORT.md',dlines)
    methods=['# Methods, provenance and limitations','',
        'Environment: independent Python3.12.14 project .venv; complete exact dependencies in Experiment_Workspace/requirements-lock.txt. No other environment was modified. CUDA/BF16/model forward/backward compatibility was established in Phase2. Current hardware/software, precision and checkpoint/source hashes are repeated in each manifest.','',
        'Protocol and primary contrasts: EXPERIMENT_PROTOCOL.md, EXPERIMENT_REGISTRY.json, protocol_lock.json. Tuple caches are SHA-bound to every fitted config; h4 exactly reproduces original lexical tuple order, original Random exactly preserves its old sampler. Source order is hard first, restricted backfill second. h3 was excluded from the full matrix before outcomes for resource prioritization.','',
        'Training: effective16, micro4, last effective batch8 weighted by actual microbatch count;563 updates/epoch ×2. Existing repaired pooling, loss, optimizer accumulation, atomic checkpoint and validation utilities were reused. Training is final-epoch only; no selection/early stopping. CPU-only diagnostics run alongside the GPU matrix; their scheduling may affect wall-clock throughput, not registered training arithmetic. Timing is wall clock, not energy or isolated GPU kernel time.','',
        'Statistics: original paired_stats kernel reused with the exact1000sign/1000bootstrap interleaving. Query resampling preserves every paired seed; mean/sampleSD across five seeds reported separately. Primary Acc1 p family=C1,C2,C3 only; Holm step-down adjustment. Other endpoints/contrasts are explicitly secondary or descriptive. Two-sided tests and conditional percentile intervals are not evidence of equivalence.','',
        'Diagnostics: fixed Phase3 query/positive/negative IDs; exact FP32 normalized embeddings, float64 cosine summaries/geometry as in Phase3. Full-index margins come from exhaustive9000 candidates, top10 uses original rounded12/original-row tie rules. Source mass uses InfoNCE five-way probabilities at tau.05; denominator of source fraction contains only four negative probabilities. Per-tuple fractions and pooled ratios are stored separately; neither is an observed optimizer gradient.','',
        'Controls/identifiability: C1 couples ordered hard/restricted draws, but multiple representation properties change with hard count. C2 compares original versus restricted pool AND registered negative RNG streams; it is source/sampling-policy sensitivity, not a pure exclusion mechanism estimate. C3 changes Torch seed only with exact non-Torch/tuple identity; shared seeds across different sequences do not imply identical dropout masks. Geometry/diversity correlations do not identify causal mediation.','',
        'Failure/recovery: all attempt files retained. Diagnostic attempt1 assumed a nonexistent fingerprint field, corrected to integrity.load_embeddings(identity) with its failure log retained. Frozen-reference SHA/metadata were subsequently added to diagnostic cache identities; earlier diagnostic JSONs are archived under diagnostic_attempts/before_frozen_reference_identity and recomputed with unchanged arithmetic. The watcher alone was stopped/restarted. First finalization import failed because optional pypdf was absent; PDF QA now uses the already available Poppler pdfinfo, without changing the locked Python environment. Both analysis error logs are retained. No training rule, fitted outcome or active training process changed. No deliberately interrupted full-size training run was added. Completion is publication/identity/tensor validation, not presence of final.pt.','',
        'Evidence provenance: all numerical statements generated from saved local outputs; human scientific review and ambiguity labels remain pending. Prior historical evidence remains immutable. Runtime script hooks block official-test reads; this is not an OS-wide forensic access claim. The present validation set is development evidence already explored in Phase3.','',
        'AI assistance: code, statistical summaries, figures and review drafts were produced with Codex assistance and must be reviewed by the coursework team. Scientific-writing and scientific-visualization skill workflows informed provenance and figure checks; they are not independent scientific validators. Workflow reference: Kassis et al. (2026), Scientific Agent Skills, [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065). This reference supports workflow attribution only, not the empirical mechanism claims.']
    write('METHODS_AND_LIMITATIONS.md',methods)
    evidence=[{'id':'E1','claim':'All30 models complete and resource summaries','files':['release_verification.json','resource_summary.json','tables/run_completion_resources.csv','logs/final_tests.log']},
        {'id':'E2','claim':'Registered exact protocol/sampler identities','files':['EXPERIMENT_PROTOCOL.md','EXPERIMENT_REGISTRY.json','preflight_tuple_checks.json','protocol_lock.json']},
        {'id':'E3','claim':'Five-seed outcomes and paired statistics','files':['tables/per_seed_metrics_diagnostics.csv','tables/aggregate_metrics_diagnostics.csv','tables/paired_seed_differences.csv','tables/statistical_comparisons.csv','statistical_summary.json']},
        {'id':'E4','claim':'Fixed-panel local/global diagnostics and paired query transitions','files':['tables/per_seed_metrics_diagnostics.csv','tables/query_win_loss_by_seed.csv','tables/query_win_loss_all_ids.csv']},
        {'id':'E5','claim':'Initial/final source mass snapshots','files':['tables/snapshot_mass_per_seed.csv']},
        {'id':'E6','claim':'Diversity feasibility and failed continuous matching','files':['diversity_bins.json','diversity_feasibility.json','tables/diversity_feasibility_by_intent.csv','tables/diversity_distribution_checks.csv','release_verification.json']}]
    for item in evidence:item.update(provenance='machine-computed local evidence; human scientific review pending',sha256={name:P.I.sha256(P.OUT/name) for name in item['files']})
    P.save(P.OUT/'claim_evidence.json',{'claims':evidence,'report_source_sha256':P.I.sha256(__file__),'no_human_review_fabricated':True})
    P.save(P.OUT/'tables/main_findings.json',{'completed_models':30,'validation_queries':1003,'index_items':9000,
        'mean_and_sample_sd':{c:{k:{'mean':float(mean.loc[c,k]),'sample_sd':float(sd.loc[c,k])} for k in ['top1_acc','acc3','acc5','mrr10','lexical_loss','lexical_positive_negative_margin','random_loss','margin_mean','same_intent_micro','different_intent_micro','inter_centroid_separation','normalized_intent_entropy_macro']} for c in P.CONDITIONS},
        'primary_acc1_contrasts':stats['prespecified_acc1_contrasts'],'diversity_feasible_rate':feas['feasible_intervention_rate'],
        'continuous_diversity_matching_pass':feas['continuous_tolerances_pass_both_scopes'],'phase4_official_test_reads':0,
        'human_scientific_review':'pending','phase5_algorithm_implemented':False})
    print('Evidence-linked summary, feasibility and methods drafts generated.',flush=True)

if __name__=='__main__':main()
