"""Scientific review consolidation, not the coursework final report or slides."""
import math
import numpy as np
import pandas as pd
import shared6 as P
def write(name,text):P.I.atomic_write(P.OUT/name,lambda p:p.write_text(text.strip()+'\n',encoding='utf-8'))
def main():
    P.ready();f=pd.read_csv(P.OUT/'tables/test_metrics_per_seed.csv');stats=P.read(P.OUT/'FINAL_STATISTICAL_RESULTS.json');main=f[f.population=='duplicate_excluded'];mean=main.groupby('method').mean(numeric_only=True)
    primary=[x for x in stats['comparisons'] if x['scope']=='primary' and x['endpoint']=='correct'];r1,r2=primary
    cal=P.read(P.ROOT/'Phase5_Experiments/calibration.json');modes=pd.read_csv(P.OUT/'tables/drift_initial_modes.csv');snaps=pd.read_csv(P.OUT/'tables/drift_exact_snapshots.csv');online=pd.read_csv(P.OUT/'tables/drift_online_scopes.csv');effects=pd.read_csv(P.OUT/'tables/intent_subset_effects.csv')
    fmt=lambda g,key,scale=1:f'{g[key].mean()*scale:.4f} ± {g[key].std(ddof=1)*scale:.4f}'
    kept=(mean.loc['original_random','lexical_panel_loss']-mean.loc['sbcl','lexical_panel_loss'])/(mean.loc['original_random','lexical_panel_loss']-mean.loc['vanilla','lexical_panel_loss'])
    evaluations=[P.read(P.OUT/'runs'/e['evaluation_id']/'evaluation_manifest.json') for e in P.registry()['evaluations']]
    lines=['# Phase6 执行与科学审查总结','',
        '本文件及配套材料是科学审查/展示准备材料，不是PPT或最终课程报告。完成冻结方法的既有官方benchmark跟进；官方test曾在原研究使用，不能称为完全未触碰的独立确认集。没有新训练、超参搜索、Adaptive SBCL实现、checkpoint选择或test驱动调整。','',
        '## 验证、冻结与完成','',
        '先冻结精确权重、25检查点SHA、数据/划分/模型/环境与主分析规则，再进行新test预测。Phase5独立复核15模型、五Vanilla全部参数/1126损失/验证预测精确复现、训练内90000元组校准、Uniform初始mass约束及查询对齐验证C1/C2/CI/p/Holm全部通过；11项聚焦原测试通过（排除优化器更新测试），4项新测试通过。未发现影响Phase5结论的实质实现缺陷；历史环境/初始化全过程仍不是完整可恢复。',
        '25/25新评估完成：Phase5三条件×5、Phase4 Original/Restricted Random各5。复用25份兼容指纹的索引嵌入，仅生成test query嵌入，FP32、9000穷举候选、round12稳定tie规则未变。七个normalized index overlaps为554,976,977,1432,1474,2149,3070，主集3073，全量3080另报。诊断面板6160行，共用positive/negative IDs；构造器先精确复现Phase3验证面板。',
        f'评估记录墙钟合计 {sum(x["seconds"] for x in evaluations):.2f}s；没有模型更新。训练内初始模式探针亦无backward/optimizer，模型digest未变，初始实际online概率重放误差均<2e-6。详见phase5_verification.json、drift_manifest.json与25份evaluation_manifest.json。','',
        '## 官方测试结果：五seed均值±样本SD','']
    for pop,title in [('duplicate_excluded','主分析：去重3073'),('all_test','可比性/稳健性：完整3080')]:
        lines += [f'### {title}','','| 方法 | Acc1 (%) | Acc3 (%) | Acc5 (%) | MRR10 | Macro intent Acc1 (%) |','|---|---:|---:|---:|---:|---:|']
        for method in ['original_random','restricted_random','vanilla','uniform','sbcl']:
            g=f[(f.method==method)&(f.population==pop)];lines.append(f'| {P.LABELS[method]} | {fmt(g,"acc1",100)} | {fmt(g,"acc3",100)} | {fmt(g,"acc5",100)} | {fmt(g,"mrr10")} | {fmt(g,"macro_intent_accuracy",100)} |')
        lines.append('')
    lines += ['## 两项主要比较：去重Acc1','',
        '| 对比 | 配对效应±seed SD (pp) | 未校正query CI95% | randomization p | Holm p |','|---|---:|---:|---:|---:|']
    for r in primary:lines.append(f'| {r["comparison"]}: SBCL−{r["right"]} | {r["mean_difference"]:+.4f} ± {r["paired_seed_sample_sd"]:.4f} | [{r["ci95_unadjusted"][0]:.4f},{r["ci95_unadjusted"][1]:.4f}] | {r["randomization_p"]:.8f} | {r["holm_adjusted_p_two_primary"]:.8f} |')
    lines += ['', '两项五seed差值均全正，Holm后均通过.05。C1逐seed差值(pp)：'+', '.join(f'{v:.4f}' for v in r1['per_seed_differences'].values())+'；C2：'+', '.join(f'{v:.4f}' for v in r2['per_seed_differences'].values())+'。',
        '重采样各10000次、seed7607，1000sign后1000bootstrap交错十批；query保留全部五个配对模型。区间未校正，条件于这五对已拟合模型，不是seed总体区间；Monte Carlo p的最小分辨率为1/10001，非p=0。完整3080和其他终点是次要/描述性，主要family仅上述两项。',
        f'SBCL仍比Original/Restricted Random均值低 {100*(mean.loc["original_random","acc1"]-mean.loc["sbcl","acc1"]):.4f}/{100*(mean.loc["restricted_random","acc1"]-mean.loc["sbcl","acc1"]):.4f}pp。Random比较为描述性，不作等效/非劣效检验，也不宣称SBCL超过Random。','',
        '## 测试集local–global权衡','',
        '| 方法 | unweighted hard loss↓ | hard margin↑ | random-panel loss↓ | 全索引margin↑ |','|---|---:|---:|---:|---:|']
    for m in ['original_random','restricted_random','vanilla','uniform','sbcl']:
        v=mean.loc[m];lines.append(f'| {P.LABELS[m]} | {v.lexical_panel_loss:.6f} | {v.lexical_panel_margin:.6f} | {v.random_panel_loss:.6f} | {v.retrieval_margin_mean:.6f} |')
    lines += ['',f'SBCL保留部分hard loss收益，但从Vanilla的.542886退至.822708；以Original Random1.087549为参照，保留Vanilla loss reduction的 {kept*100:.2f}%（描述性比例，不是新正式成功阈值）。Hard margin .103436已接近Random .106102，而Vanilla为.157128。全索引margin从.084529恢复到.101919，仍低于Random .141709。构造的hard panel不是自然难查询总体，不能替代全局检索。',
        'Uniform的hard loss低于SBCL而hard margin更小，说明局部指标也不完全同向；其Acc1低于Vanilla的均值，但MRR/Acc3/5不应一概称作失败。此阶段支持全局部分恢复与局部代价的权衡，未识别唯一概率/几何中介。','',
        '## 查询/意图稳健性','',
        'C1主集每seed平均SBCL-only71.0、Vanilla-only43.0，净28查询；44/77意图平均效应正、19负，3意图五seed全正、0全负。前5意图仅占所有正向query贡献的30.43%（分母为正向贡献总量，不是净增益）；收益并非只来自极少数意图，但绝非普遍获益。C2平均exclusive65.2/33.4，44意图正、16负，4全正、1全负。',
        'SBCL−Original为28意图均值正、32负，平均exclusive40.2/46.2，净−6查询。TFIDF成功2238/失败835查询，C1效应+.7596/+1.3174pp；失败子集仅4/5seed正且SD较大。全部细分为预定描述性分析，不作逐意图显著性/模型选择。代表案例按冻结的最大seed计数→最小ID规则，含SBCL失败与双方失败；详见QUERY_CASES.md及完整JSON，均非人类语义注释。','',
        '## 校准漂移与研究结论','',
        'Frozen全90000训练tuple校准pooled hard=50%；实际在线SBCL为28.680%，per-tuple均值39.676%；同一批首16探针在cached/evalFP32约52.39%、evalBF16约52.28%、初始trainBF16+dropout约46.80%，参数未更新。最终eval-mode全训练tuple pooled约42.18%、per-tuple49.12%。模式/精度/样本组成、表示变化及mass-weighted聚合都需区分，不能把全部漂移归因于embedding evolution，更不能说漂移造成了性能变化。数学推导与缺失证据见CALIBRATION_DRIFT_ANALYSIS.md。',
        '最安全的结论：原始hard采样在该协议下有局部收益却可能损害全局检索；count不等于softmax质量；固定同tuple的source-specific loss相对Vanilla与初始化mass-matched Uniform，在探索性验证及冻结benchmark跟进上均改善Acc1，但没有超过Random，且牺牲部分局部收益。SBCL应解释为初始化校准的固定源重加权，不是保证连续平衡的算法，也不声称文献创新。',
        '局限：单Banking77/单MiniLM/原预算/五seed；test先前使用、validation多阶段探索；queryCI非seed总体不确定性；Uniform只匹配初始化均值而非全训练动态；中间epoch参数、逐tuple在线logits及源参数梯度贡献不全；人类ambiguity审查未完成，不能声称false-negative污染。','',
        '## 汇总与展示准备','',
        'UNIFIED_EXPERIMENT_REGISTRY.json记录60次完整拟合：原始15、机制诊断0、Phase4剂量/控制30、Phase5损失干预15。五个Vanilla重复执行不是五个新独立方法；Frozen/TFIDF/RRF不是五seed训练。FINAL_RESULTS_TABLE.csv逐行标明study/cohort/split/population，空白代表未测或SD不适用，绝不混淆validation/test。',
        '已准备10组PNG≥320dpi/矢量PDF、8项证据矩阵、四研究叙事和初步内容提纲。11月30日前不需要再训练才能形成完整研究故事；优先团队科学复核、图表/措辞检查和排练。Adaptive SBCL建议展示后再单独注册研究，不实现、不选test最优target、不假定50/50最佳。此处未制作PPT或最终报告。','',
        'AI/工具归因：材料由Codex协助生成，团队人工科学审查与作者责任待履行。scientific-writing/scientific-visualization流程用于证据和图表核查；工具工作流参考[Kassis等,2026,arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)，不作为经验机制证据。到Phase6停止。']
    write('PHASE6_SUMMARY.md','\n'.join(lines))
    # Drift report: mathematical identities plus actual mode/snapshot evidence.
    s=snaps[snaps.condition=='sbcl'];mode=modes[modes.condition=='sbcl'].groupby('mode').mean(numeric_only=True)
    dlines=['# SBCL calibration drift：数学分解与可观测边界','',
        '没有新训练。使用既有Phase5逐update真实forward日志、已有Frozen/final index嵌入，并进行首16固定训练tuple的匹配前向模式探针。探针有grad-enabled forward以保留原backend，但没有backward/optimizer；模型state digest前后完全相同，诊断开关的logits和CPU/CUDA RNG相同，初始实际在线概率重放均<2e-6。','',
        '## 精确关系','',
        '令 H_i=Σ_h exp(z_h), R_i=Σ_r exp(z_r), a=w_h,b=w_r；z=cosine/tau。正例权重1。',
        r'ρ_i = aH_i/(aH_i+bR_i) = sigmoid(log(a/b)+log H_i−log R_i).',
        r'm_i = (aH_i+bR_i)/(exp(z_pos)+aH_i+bR_i).',
        r'F_pooled = Σ_i m_iρ_i / Σ_i m_i = E[ρ] + Cov(m,ρ)/E[m].','',
        'Positive在每tuple条件source fraction中相消，但通过m_i改变pooled权重。Uniform共同c对固定表示的ρ_i相消，却可改变F_pooled。平均individual logit差不等于source logsumexp差，sigmoid(mean gap)也不等于平均ρ。日志只有均值时不能虚构逐tuple LSE gaps。',
        f'实际固定log(a/b)={math.log(cal["weights"]["sbcl"][0]/cal["weights"]["sbcl"][1]):.9f}。梯度对z_neg为p_neg、对z_pos为p_pos−1；模型参数梯度还乘依赖向量/Jacobian，可能相互抵消，因此这些source概率不是参数梯度贡献。','',
        '## 首16匹配探针：五seed均值','',
        '| 模式 | pooled hard | mean tuple hard | negative mass | exact source LSE gap mean |','|---|---:|---:|---:|---:|']
    for label in ['cached_frozen_same16','eval_FP32','eval_BF16','initial_train_BF16_dropout']:
        v=mode.loc[label];dlines.append(f'| {label} | {v.hard_fraction_pooled:.6f} | {v.hard_fraction_tuple:.6f} | {v.negative_mass:.6f} | {v.exact_source_LSE_gap_mean:.6f} |')
    dlines+=['','首16×5只是80个anchor的匹配探针，不是90000校准总体，故其Frozen pooled52.39%不应强行等于总体50%。FP32 cached/eval一致；eval BF16改变很小，切换dropout训练模式在更新前已改变分配。不能把这一小探针当全训练总体的模式因果效应估计。','',
        '## 全训练元组的精确eval snapshots','', '| Snapshot | pooled across all5 seeds | tuple fraction mean | negative mass | Cov(m,ρ) | source LSE gap mean |','|---|---:|---:|---:|---:|---:|']
    for label,g in s.groupby('snapshot',sort=False):
        mass=g.negative_mass.mean();hard=g.hard_mass.mean();rho=g.hard_fraction_tuple.mean();dlines.append(f'| {label} | {hard/mass:.6f} | {rho:.6f} | {mass:.6f} | {hard-mass*rho:.8f} | {g.exact_source_LSE_gap_mean.mean():.6f} |')
    dlines+=['','Frozen总体50%→最终eval pooled42.18%，显示固定权重在更新后的eval表示上未维持原pooled校准目标；但per-tuple均值49.81%→49.12%变化很小，负协方差使pooled更低。实际在线pooled28.68%与per-tuple39.68%间更大的差距，同样有精确mass加权分解；不应以一个平均cos gap解释全部漂移。','',
        '## 实际在线日志','',
        'drift_online_trajectory.csv保存全部16890行及mean(H cosine−R cosine)/tau代理；drift_online_scopes.csv保留all/epoch1/epoch2/first50/last100，每seed分别计算概率、正例概率、cosine、proxy gap和Cov。pooled=tuple mean+Cov/m的全部行恒等式通过测试。SBCL全程合并all5 pooled28.68%，epoch1约28.95%、epoch2约28.20%、末100约29.78%；per-tuple均值从epoch1约37.29%到epoch2约42.06%。表示/权重/mass聚合共同变化，单一均值可能掩盖差异。','',
        '可支持：初始化校准并非持续source balance；训练模式在参数更新前已改变分配，最终eval表示也偏离原pooled目标，固定权重与演化表示存在目标失配。不可支持：所有21个百分点在线漂移均由表示变化导致、drift导致最终performance、source probability等于model-parameter gradient contribution。',
        '缺失：没有逐tuple完整online logits、所有中间epoch模型权重或源参数梯度向量，无法恢复精确逐步LSE-gap分布或拆分全部模式/优化路径。只把已有真实日志、初始有限模式探针、最终eval snapshots分别报告。建议术语：initialization-calibrated fixed source reweighting，SBCL保留为临时工作名。']
    write('CALIBRATION_DRIFT_ANALYSIS.md','\n'.join(dlines))
    write('ADAPTIVE_SBCL_FEASIBILITY.md','''# Adaptive SBCL：设计可行性，尚未实现

固定源权重的实际source分配明显漂移，因此动态干预值得未来研究；当前证据不说明维持50/50最优，更不应从官方test选target。成功的固定SBCL在实际train-mode约28.68% pooled hard，且部分局部收益损失，问题应是global/local效用而非机械追求等份额。

建议展示后再做，不是11月30日前的必要研究。当前60次完整拟合、25个冻结test评估已足以形成四研究叙事；先团队复核、完善图表/措辞和排练。未实现Adaptive trainer或训练任何新模型。

未来另行注册可区分三个问题：固定weights/target选择效应、相同target下固定与动态的adaptation效应，以及总体negative-mass变化效应。保持同一Hard50 tuple/input顺序/positive/Torch seeds/预算；包括Vanilla、固定训练内校准权重、aiming SAME predeclared target的动态规则，以及匹配实际mass轨迹的uniform控制。现有Uniform仅匹配Frozen总体初始均值，不能充当全程控制。

可考虑的设计（非代码/未执行）：从同一forward获取detached概率，使用预先固定窗口/EMA估计，按log-weight ratio作有界、小步、平滑更新，保持wh+wr=2和正值。须先定义target是train/dropout还是固定eval reference统计、pooled还是per-tuple；不同口径不可互换。η、bounds、窗口和target用训练内稳定性或独立pilot预设，不能依据本次test准确率反推；不在此给出获胜target数值。

主要global指标、局部收益保留判据、所有seed和多重比较family须在新结果前定义。记录actual probabilities、logit derivatives及若需机制解释的参数梯度向量/方向，保留失败与振荡。动态source调节可能改变总negative mass，需适当匹配控制；不可把目标命中等同效用或因果机制证明。任何后续独立评估应在科学审查后另行授权，旧benchmark不能重新叫盲测。
''')
    claims=[
        ('1 Negative sampling affects retrieval','StudyI historical Lexical−Random −1.1818pp, queryCI[−1.6883,−.6818], p=.00009999','Original Torch policy differed by arm; Phase4 same-policy means support direction but primary3 Holm not significant.','Historical prespecified conditional query test; not universal hard-negative harm.','在原始实现和预算下，采样策略组合改变了检索表现。',['Phase1_Audit/independent_results.json','Phase4_Experiments/statistical_summary.json']),
        ('2 Hard negatives yield local benefits','StudyII validation hard loss Random1.030936/Lexical.410755; Phase6 main Vanilla.542886 versusRandom1.087549.','Constructed labelled panel; not all naturally hard queries or human ambiguity.','Descriptive common tuples, not sampler-own training loss.','hard训练在共同候选诊断中有可测局部收益。',['Phase3_Analysis/tables/m03_common_validation_summary.csv','Phase6_Evaluation/tables/test_metrics_per_seed.csv']),
        ('3 Local benefits need not improve global retrieval','Original local gains coexist with lower global accuracy; newSBCL raisesglobal but hard loss.542886→.822708.','Uniform hardloss lower thanSBCL while accuracy lower; different local summaries also disagree.','Post-hoc diagnostics with controlled interventions; no proven mediator.','局部和全局指标需并列，不把一个局部loss当整体检索替代。',['Phase6_Evaluation/tables/test_metrics_per_seed.csv','Phase5_Experiments/tables/per_seed_metrics_diagnostics.csv']),
        ('4 Counts do not determine allocation','Phase4 Hard25 final pooled74.20% despite25%count; actualVanilla online84.725% despite50%count.','Snapshots versus actual forwards distinct; probabilities are not parameter-gradient fractions.','Descriptive/mechanical softmax identity, not performance causation.','负例数量比例不等于相对softmax质量或logit系数。',['Phase4_Experiments/tables/snapshot_mass_per_seed.csv','Phase5_Experiments/tables/online_global_mass_by_condition_scope.csv']),
        ('5 Source weighting improves Vanilla in studied setting',f'Main3073 C1 +{r1["mean_difference"]:.4f}pp, CI[{r1["ci95_unadjusted"][0]:.4f},{r1["ci95_unadjusted"][1]:.4f}], Holm={r1["holm_adjusted_p_two_primary"]:.8f}.','Still belowRandom point mean; local benefits partly lost; benchmark previously used.','Controlled fixed tuples/init/budget,5 positive seed effects; query-conditional.','冻结的源加权干预在这个设置中部分恢复Mixed的全局质量。',['Phase6_Evaluation/FINAL_STATISTICAL_RESULTS.json','Phase6_Evaluation/phase5_verification.json']),
        ('6 Initial uniform attenuation does not reproduce the improvement',f'Main3073 C2 +{r2["mean_difference"]:.4f}pp, CI[{r2["ci95_unadjusted"][0]:.4f},{r2["ci95_unadjusted"][1]:.4f}], Holm={r2["holm_adjusted_p_two_primary"]:.8f}.','Onlyinitial mean-mass matched; tuple distributions/online trajectories differ;Uniform some secondary metrics improve.','Controlled loss contrast; not pure isolation of every dynamic mechanism.','源特异加权优于这项初始化匹配控制，不能推成所有衰减策略均无效。',['Phase6_Evaluation/FINAL_STATISTICAL_RESULTS.json','Phase5_Experiments/calibration_matching_limits.json']),
        ('7 Fixed weights do not sustain balance','Frozen pooled50%, initialmatchedtrain probe46.80%, finaleval42.18%, actualonline28.68%.','Small matched probe versus fullpopulation; covariance and mode effects, missingintermediate logits.','Observedforward/no-update probe and exactidentity, not performance cause.','SBCL是初始化校准的固定源重加权，不保证连续50/50。',['Phase6_Evaluation/tables/drift_initial_modes.csv','Phase6_Evaluation/tables/drift_exact_snapshots.csv','Phase6_Evaluation/drift_manifest.json']),
        ('8 Generalization remains scoped','Validation and frozen previously-used benchmark havepositive matched-control effects; both3073/3080 reported.','Single dataset/model/budget,5seeds, benchmarkreuse; no independent newholdout, Random highermean, humanreview incomplete.','Not seed-population/untouchedconfirmation, no equivalence/novelty/false-negative claim.','可报告Banking77既有benchmark跟进证据，广泛泛化和唯一机制仍未建立。',['Phase6_Evaluation/FINAL_RESULTS_TABLE.csv','Phase6_Evaluation/FINAL_EVALUATION_PROTOCOL.md'])]
    matrix=['# Consolidated scientific evidence matrix','', '科学审查用。Supporting ≠ sole causal explanation；所有scope/反证与主结论共同保留。','', '| Claim | 数值证据与study | 反证/限定 | 统计类型 | 安全表述 | Sources |','|---|---|---|---|---|---|']
    for claim,num,contra,status,safe,sources in claims:matrix.append('| '+' | '.join([claim,num,contra,status,safe,', '.join(sources)])+' |')
    write('CONSOLIDATED_EVIDENCE_MATRIX.md','\n'.join(matrix))
    write('RESEARCH_STORYLINE.md',f'''# 四项研究的科学叙事提纲

这是审查与展示准备，不是最终报告。问题：在同一意图检索框架/预算下，更“hard”的负例是否更好？最初预期lexical hard能改善训练，原始结果却相反。

## Study I — 原始受控比较
协议：Banking77固定index9000，MiniLM同revision，explicit4neg、tau.05、两epoch、五seed。原始Random/Lexical/Mixed与TFIDF/Frozen/RRF比较；Historical Lexical−Random test−1.1818pp、queryCI[−1.6883,−.6818]。意外结果是hard不自动提升全局检索。原始Torch arm policy和历史环境边界须交代，不能说所有hard universally bad。

## Study II — 机制诊断
复用已验证表示和真实tuples；hard更难、负例intent entropy低，共同hard panel上却更好。局部判别、全局margin和几何并非同一目标；count50%不等于pooled mass50%。人类ambiguity未标注，因此false-negative污染未证。此项分析无新拟合、不作因果机制证明。

## Study III — 剂量与敏感性
30新完整fits：固定restricted random backfill的h0/1/2/4，原始Random源池对照、同tuple Torch s/s+1敏感性。h4保持原Lexical抽样序列，Hard50只有source pools相同而RNG不同。局部随hard增多改善，平均全局margin降低；剂量Acc1非严格单调。预设C1–C3 Holm均未达.05，不能把描述性曲线包装成确认性结论。Diversity feasibility虽49.97%可增标签，连续匹配容差失败，是需要保留的负结果。

## Study IV — 固定tuple的loss干预与冻结评估
提出工作名SBCL：训练内Frozen校准log weights，保留positive1、wh+wr2；Uniform初始mean negative mass匹配。15fits，全5 Vanilla精确重放Phase4 Hard50。验证C1/C2通过Holm；再冻结25 checkpoints/weights/protocol，main3073 testC1 +{r1['mean_difference']:.3f}pp,C2 +{r2['mean_difference']:.3f}pp，Holm各.00019998。benchmark已使用，不能叫untouched confirmation。SBCL未超过Random均值，并牺牲局部收益；实际online28.68%不维持50/50。

## 四个核心贡献（措辞有界）
1. 在明确预算/实现下给出hard-negative intuition的可复核反例。
2. 用共享局部任务、全索引检索和概率/几何诊断区分local/global效果及count/mass。
3. 用constant-source dose/Torch/source-pool控制收窄解释，同时保留不显著和匹配失败。
4. 固定tuple的source-specific objective相对fresh Vanilla与初始化匹配Uniform有受控改进及冻结benchmark跟进；作为部分恢复、非新SOTA/唯一机制。

最强量化：原始−1.1818pp；Phase6 main两项CI完全正；五个Vanilla完整复现Phase4 Hard50、训练calibration无val/test、25eval同index、完整SD与conditional CI。60次完整fits含重复控制，不是60种新方法。

展示必选：fig01、fig03、fig05、fig07、fig08、fig09（可按时长合并）；fig02/04简化为一张支持机制/控制的图。附录/报告：完整31行results、macro/full3080、77intent/TFIDF、全部seed、历史reconciliation、calibration math、病例、完整manifest。不要把工程修复时间线作为研究主线。

不能支持：SBCL超过/等效Random、跨任务普适、机制唯一因果、probability等于参数梯度、false-negative污染率、持续source balance或算法文献新颖。未来优先科学审查、独立评估设计和校准漂移机制检查；Adaptive放在展示后另注册。AI辅助与工作流引用见PHASE6_SUMMARY，科学责任与人工审查属于团队。
''')
    write('PRESENTATION_CONTENT_OUTLINE.md','''# 初步展示内容提纲（未生成PPT）

建议12个内容块，按实际规定时长合并，不假定已获准最终slide数量。

1. 研究问题：更hard的负例是否一定改善intent retrieval？一句话给出范围，不抢先声称新算法胜过Random。
2. 任务/协议：9000 index、relevance=intent match、四explicit negatives、原预算/五seed；说明global retrieval而非分类器。
3. StudyI意外结果：fig01，原始六系统与Lexical−Random paired differences；历史cohort标签清楚。
4. StudyII诊断：fig02/03，hard更难/少样、共享hard panel收益与global损失；快照不是梯度。
5. StudyIII控制：fig04，restricted h0与Original区别、nested dose、Torch敏感性；C1–C3 Holm未过和diversity匹配失败保留。
6. StudyIV动机与实际loss：fig05，positive1、logweights、训练-only根求解；SBCL是初始化校准的固定重加权。
7. 公平控制与验证：fig06，same tuples/init/Torch、fresh Vanilla重放、Uniform初始mass匹配；validation已探索。
8. Actual online：fig08，固定weights下28.68%而非50/50；probability不等于parameter gradient。
9. 冻结测试：fig07，25eval/no fitting、main3073与完整3080、两个主要queryCI/Holm。明确test先前已用。
10. 代价与反证：fig09/10，local收益部分丢失，Random均值仍高，展示一个成功及一个SBCL失败，拒绝挑选只利好病例。
11. 四个有界贡献与局限：单dataset/model/budget、query conditional、控制只匹配init均值、humanreview未完成。
12. 结论与未来：partial recovery而非SOTA；Adaptive/独立评估设计展示后再审查，不临时补训练。

五人分工可按原始协议/结果、机制、控制实验、SBCL方法/验证、最终test/局限划分；接口统一method names、colors、split labels和统计措辞。工程审计详细资料放appendix，不占每人主叙事。

## 可能的老师问题与有界回答
- 为什么不用Random？其均值仍最好；研究贡献是解释负采样直觉失败和混合loss的部分恢复，不是宣布新SOTA。
- 有test leakage吗？权重训练-only，Phase6先freeze才新预测；但benchmark已历史使用、validation已探索，不能叫独立blind confirmation。
- wh为什么很小？logit/softmax指数与tau.05放大hardness差；wh+wr2不等于probability50/50，方程与root残差可核。
- Uniform证明唯一机制了吗？不。只匹配Frozen总体初始mass，在线轨迹和逐tuple分布仍不同。
- 28.68%是否最佳？没有测过最佳target；不能从成功fixed model反推最优，更不应以test选动态target。
- 为什么不报参数梯度份额？仅记录实际forward概率与解析logit系数；参数Jacobian/向量方向未分解。
- 五seed和CI怎么理解？SD描述五个fits；query bootstrap整块保留五seed，CI条件于模型，不是seed总体CI。
- 七overlap如何排？按原normalize、仅固定index匹配，排整query得3073；3080另报，无看结果选集合。
- false negatives证据？人工review仍未完成，不能从跨label相似度推断污染。
- 是否local和global都赢？没有；SBCL hard loss比Vanilla高，部分local收益丢失、Random mean仍高。
- 60run都是独立新条件吗？不是，含重复控制/五Vanilla bitwise重放，机制study无新拟合。

展示前必要工作是团队科学复核、统一数值/图注与排练；不需要追加训练来形成完整叙事。未制作PPT或最终课程报告。
''')
    P.save(P.OUT/'scientific_claims.json',{'claims':[{'claim':a,'evidence':b,'qualifier':c,'statistical_scope':d,'safe_wording':e,'files':fs,'sha256':{x:P.I.sha256(P.ROOT/x) for x in fs}} for a,b,c,d,e,fs in claims],
        'report_source_sha256':P.I.sha256(__file__),'human_scientific_review':'pending','no_parameter_updates_or_adaptive_implementation':True})
    P.save(P.OUT/'execution_summary.json',{'test_evaluations':25,'full_training_runs_in_inventory':60,'new_training_runs':0,'initial_probe_backward_or_optimizer_steps':0,
        'evaluation_seconds_sum':sum(x['seconds'] for x in evaluations),'primary_comparisons':primary,'test_hard_loss_benefit_retained_relative_original':float(kept),
        'test_reads_after_freeze_and_phase5_gate':True,'new_tests_passed':4,'focused_phase5_tests_passed':11,'presentation':'2026-11-30 per user','additional_training_before_presentation':'not necessary/recommended','adaptive':'design only, after presentation if authorized'})
    print('Scientific summary,8-claim matrix,drift/adaptive design and four-study outline generated.',flush=True)
if __name__=='__main__':main()
