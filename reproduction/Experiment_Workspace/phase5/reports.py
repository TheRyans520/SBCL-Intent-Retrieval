"""Evidence-linked Phase5 summary draft generated only from all15 saved outcomes."""
import numpy as np
import pandas as pd
import analysis_shared as A
P=A.P

def write(name,lines):P.I.atomic_write(P.OUT/name,lambda p:p.write_text('\n'.join(lines)+'\n',encoding='utf-8'))
def main():
    assert P.read(P.OUT/'release_verification.json')['models_verified']==15
    registry=P.registry();cal=P.read(P.OUT/'calibration.json');stats=P.read(P.OUT/'statistical_summary.json');resource=P.read(P.OUT/'resource_summary.json')
    frame=pd.read_csv(P.OUT/'tables/per_seed_metrics_diagnostics.csv');means=frame.groupby('condition').mean(numeric_only=True);sds=frame.groupby('condition').std(numeric_only=True)
    online=pd.read_csv(P.OUT/'tables/online_summary_per_seed.csv');refs=pd.read_csv(P.OUT/'tables/contextual_reference_metrics.csv')
    globalmass=pd.read_csv(P.OUT/'tables/online_global_mass_by_condition_scope.csv')
    repro=P.read(P.OUT/'vanilla_phase4_reproduction.json');exact=sum(x['all_final_tensors_exact'] and x['all_losses_exact'] and x['query_top10_id_changes']==0 and x['validation_metrics_exact'] for x in repro)
    original=refs[refs.condition=='original_random'].mean(numeric_only=True);restricted=refs[refs.condition=='restricted_random'].mean(numeric_only=True)
    retained=(original.lexical_loss-means.loc['sbcl','lexical_loss'])/(original.lexical_loss-means.loc['vanilla','lexical_loss'])
    retained_restricted=(restricted.lexical_loss-means.loc['sbcl','lexical_loss'])/(restricted.lexical_loss-means.loc['vanilla','lexical_loss'])
    fmt=lambda c,m,scale=1:f'{means.loc[c,m]*scale:.4f} ± {sds.loc[c,m]*scale:.4f}'
    lines=['# Phase5：固定元组的 source-balanced loss 研究','',
        '机器计算的科学审查稿，团队人工审查待完成。Phase3/4驱动的探索性跟进；SBCL为临时工作名，不声称文献级创新。定义、权重和两个主要对比在本阶段新模型结果前本地冻结。已使用的验证集不是独立确认集。','',
        '## 实际完成与校准','',
        f'15/15模型完成：Vanilla Mixed、SBCL、Uniform各五个配对seed13/29/43/71/101。每模型使用相同Phase4 Hard50元组/anchor/positive、Torch s、原始MiniLM/优化器/BF16/两epoch/1126更新。合计16890更新、270000训练tuple、1080000负例；未访问官方test，未执行额外配置或超参搜索。注册ID {registry["experiment_id"]}。',
        f'SBCL权重 wh={cal["weights"]["sbcl"][0]:.12g}, wr={cal["weights"]["sbcl"][1]:.12g}，和为2；Uniform c={cal["weights"]["uniform"][0]:.12g}。仅用90000 Frozen训练tuple校准：SBCL初始pooled hard=.50，SBCL/Uniform初始mean negative mass={cal["diagnostics"]["sbcl"]["negative_mass_mean"]:.12f}。权重全程固定；初始化目标不保证在线或最终平衡。见 CALIBRATION_REPORT.md、METHOD_SPECIFICATION.md。 [E1]',
        f'13项自动测试通过。15个模型的checkpoint/resume、optimizer1126步、全部在线行、嵌入/预测/指标哈希均通过独立release检查；每seed三条件的最终保存Torch RNG状态相同。{exact}/5个Vanilla与Phase4 Hard50的全部参数、1126损失值、验证top10 IDs及指标精确一致；详见 vanilla_phase4_reproduction.json。 [E2]','',
        f'GPU训练循环墙钟 {resource["training_minutes_sum"]:.3f}min，验证 {resource["evaluation_minutes_sum"]:.3f}min，完整尝试墙钟之和 {resource["attempt_wall_seconds_sum"]/60:.3f}min；PyTorch peak allocated/reserved {resource["peak_allocated_GiB_max"]:.3f}/{resource["peak_reserved_GiB_max"]:.3f}GiB，本地run artifacts {resource["run_artifacts_bytes"]/2**30:.3f}GiB。训练时间包含在线诊断与epoch写入，不是CUDA kernel profiler时间；少量预检/CPU分析并行可能影响墙钟。训练/验证失败尝试 {resource["failed_training_or_evaluation_attempts"]}，全部尝试保存。','',
        '## 五seed验证结果','',
        '均值±样本SD，Acc为百分比，MRR绝对值。所有结果为final epoch。','',
        '| 条件 | Acc@1 (%) | Acc@3 (%) | Acc@5 (%) | MRR@10 |','|---|---:|---:|---:|---:|']
    for c in ['vanilla','uniform','sbcl']:lines.append(f'| {P.CONDITIONS[c]["label"]} | {fmt(c,"top1_acc",100)} | {fmt(c,"acc3",100)} | {fmt(c,"acc5",100)} | {fmt(c,"mrr10")} |')
    lines += ['', '主要对照是新拟合、同tuple同seed的Vanilla和Uniform。下列Phase4参考不是本阶段新拟合模型、不是两项主要loss隔离对照。','',
        '| Phase4 contextual reference | Acc@1 mean±SD (%) |','|---|---:|']
    for c,g in refs.groupby('condition',sort=False):lines.append(f'| {c} | {g.top1_acc.mean()*100:.4f} ± {g.top1_acc.std(ddof=1)*100:.4f} |')
    lines += ['', '## 两项主要Acc1对比','',
        '效应为左减右，单位pp。查询bootstrap与双侧randomization各10000次，五seed保留在同一query内，1000sign后1000bootstrap交错；CI为未校正95% percentile，p在两项主要Acc1比较内作Holm校正。条件于这五对已拟合模型，不是seed总体区间；非显著不代表等效。','',
        '| 对比 | 配对均值±seed SD (pp) | 未校正query CI95% | p | Holm p |','|---|---:|---:|---:|---:|']
    for r in stats['prespecified_acc1_contrasts']:lines.append(f'| {r["contrast"]} {r["left"]}−{r["right"]} | {r["mean_difference"]:+.4f} ± {r["sample_sd_paired_seed_difference"]:.4f} | [{r["ci95_low"]:+.4f},{r["ci95_high"]:+.4f}] | {r["randomization_p"]:.6g} | {r["holm_adjusted_p_acc1_family2"]:.6g} |')
    lines += ['', 'SBCL相对Vanilla及Uniform的Acc@1差值在全部五seed均为正，两项主要Holm p均低于.05，支持这一固定元组、固定预算、已探索验证集设置下的干预效用。',
        f'但SBCL相对Phase4 Original/Restricted Random的均值仍低 {100*(original.top1_acc-means.loc["sbcl","top1_acc"]):.4f}/{100*(restricted.top1_acc-means.loc["sbcl","top1_acc"]):.4f}pp；这是部分恢复，不能宣称超过Random，也不能据很小差异断言等效或总体劣于Random。Uniform的Acc1均值还低于Vanilla，初始化总质量衰减没有复制SBCL的观察收益。','',
        '全部seed差值见 paired_seed_differences.csv；其他终点/参考比较均为次要或描述性，未做额外确认性解释。支持/反对/空结果须结合两个主要对比与局部收益共同解释，不按单个有利seed选方法。 [E3]','',
        '## 实际在线信号','',
        '不是初始化/最终离线快照：来自优化所用的实际dropout/BF16微批次，同一forward的detached logits/cosines，没有额外随机前向。每模型1126行，按实际anchor数聚合；pooled比率是先加总source mass再取比，不是逐update比率均值。下表为五个per-model统计量的均值；另存全五seed先合并mass再取比的 online_global_mass_by_condition_scope.csv，不能混用两种顺序。','',
        '| 条件/阶段 | mean total negative mass | mean hard mass | mean tuple hard fraction | pooled hard fraction |','|---|---:|---:|---:|---:|']
    for c in ['vanilla','uniform','sbcl']:
        for scope in ['all','epoch1','epoch2','last100']:
            g=online[(online.condition==c)&(online.scope==scope)];v=g.mean(numeric_only=True)
            lines.append(f'| {c}/{scope} | {v.negative_probability_mass:.6f} | {v.hard_probability_mass:.6f} | {v.hard_fraction_per_tuple:.6f} | {v.hard_fraction_pooled:.6f} |')
    pool={c:float(globalmass[(globalmass.condition==c)&(globalmass.scope=='all')].pooled_hard_fraction_all5seeds.iloc[0]) for c in P.CONDITIONS}
    lines += ['',f'全程先合并全部五seed再取比：Vanilla/Uniform/SBCL hard源fraction为 {pool["vanilla"]*100:.3f}%/{pool["uniform"]*100:.3f}%/{pool["sbcl"]*100:.3f}%。SBCL消除了hard主导，但转为random占较大份额，并未维持50/50。SBCL与Uniform的实际在线平均总负例质量也不同（.105360 vs .069297）；不能从C2单独识别整个优化过程中的质量控制或唯一机制。', '',
        '概率分配与logit/cosine导数可用数学关系联系，但不是model-parameter gradient source contribution。日志中的导数汇总是每tuple解析量，batch mean需再除batch大小；没有测量源特异的参数梯度范数/方向。Uniform只匹配Frozen初始化总体均值，未匹配逐tuple分布或后来优化动态。50更新图用不重叠区间、保留五条seed轨迹和sampleSD，不把时间点当独立重复。 [E4]','',
        '## 局部与全局及几何','',
        '所有共同面板都用原始UNWEIGHTED InfoNCE和同一Phase3 query/positive/negative IDs，绝不拿各方法不同的训练loss作共同分数。','',
        '| 条件 | hard loss ↓ | hard margin ↑ | random loss ↓ | full-index margin ↑ | same cosine | other cosine | gap | centroid separation |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in ['vanilla','uniform','sbcl']:
        v=means.loc[c];lines.append(f'| {c} | {v.lexical_loss:.6f} | {v.lexical_positive_negative_margin:.6f} | {v.random_loss:.6f} | {v.margin_mean:.6f} | {v.same_intent_micro:.6f} | {v.different_intent_micro:.6f} | {v.similarity_gap_micro:.6f} | {v.inter_centroid_separation:.6f} |')
    lines += ['',f'局部收益只部分保留：SBCL hard loss相对Original Random仍较低，但按contextual均值的loss reduction计算，仅保留Vanilla相对Original Random收益的 {retained*100:.2f}%（以Restricted Random为参考则 {retained_restricted*100:.2f}%）。这不是新确认性终点或通用质量百分比。SBCL hard-panel mean margin .111612已接近Original Random的.113421，远低于Vanilla的.167551；因此不是局部区分收益完全保留的无条件成功。','',
        '相对Uniform，SBCL的hard-panel loss较高（.765300 vs .700029），但平均hard margin较大（.111612 vs .060011）；局部指标也并非同向。Uniform same-intent cosine更高而different-intent cosine也很高、centroid separation较低；不能仅凭类内紧致就断言表征质量更好，更不直接称为完全collapse。','',
        '完整1003-query margins/quantiles、same/different/macro geometry、query wins/losses、TFIDF预先固定success/failure子集和全部77意图、全部5seed均保存。Intent支持量小，异质性是描述性而非逐意图显著性结论，不根据获益子集重定义方法。几何变化不能证明因果中介。 [E5]','',
        '## 复现边界与下一步','',
        'REPRODUCIBILITY_RECONCILIATION.md简要分解历史→Phase4的tuple/RNG/Torch/software/hardware/repair差异；剩余差异（含seed级方向变化）明确未解释，没有重开历史全审计。历史日志也报告torch2.11+cu128，不能把差异归因于已证的Torch升级。本阶段Vanilla→Phase4精确对比单独报告。模型、恢复状态、大型嵌入留在本地；轻量NLP_Phase5_Review.zip不包含它们或full rankings。','',
        '校准后不做weight tuning或新算法训练。PHASE6_RECOMMENDATION.md在完整证据基础上独立讨论解释和下一步；到Phase5停止，等待科学审查。验证集已被多阶段探索，query推断条件于五对模型，既不是独立确认泛化证据，也不证明不显著条件等效。人类歧义审查仍未完成，不从label间高相似度宣称false negatives。','',
        'AI协助声明：代码、统计、图和审查稿由Codex辅助生成；团队需承担科学与课程提交责任。scientific-writing/scientific-visualization工作流用于来源追踪与图表检查，不是独立科学验证。工作流引用：Kassis等(2026)，[Scientific Agent Skills, arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)，仅作工具归因，不支持经验机制结论。']
    write('PHASE5_SUMMARY.md',lines)
    evidence=[('E1','training-only calibration and frozen definitions',['calibration.json','EXPERIMENT_REGISTRY.json','EXPERIMENT_PROTOCOL.md','protocol_lock.json']),
        ('E2','completion and reproduction',['release_verification.json','vanilla_phase4_reproduction.json','resource_summary.json','logs/analysis_tests.log']),
        ('E3','validation and paired inference',['tables/per_seed_metrics_diagnostics.csv','tables/aggregate_metrics_diagnostics.csv','statistical_summary.json','tables/paired_seed_differences.csv']),
        ('E4','actual optimized forward online signals',['tables/online_summary_per_seed.csv','tables/online_50update_bins_per_seed.csv','tables/online_global_mass_by_condition_scope.csv','online_analysis_manifest.json']),
        ('E5','local/global geometry and all-query/subset evidence',['tables/per_seed_metrics_diagnostics.csv','tables/validation_query_metrics.csv','tables/query_win_loss_by_seed.csv','tables/intent_subset_effect_summary.csv'])]
    P.save(P.OUT/'claim_evidence.json',{'claims':[{'id':i,'claim':claim,'files':files,'sha256':{f:P.I.sha256(P.OUT/f) for f in files},'status':'machine-computed; human scientific review pending'} for i,claim,files in evidence],
        'source_sha256':P.I.sha256(__file__)})
    P.save(P.OUT/'mechanism_tradeoff_summary.json',{'common_hard_loss_benefit_retained_relative_to_original_random':float(retained),
        'common_hard_loss_benefit_retained_relative_to_restricted_random':float(retained_restricted),
        'all5seed_online_hard_fraction_pooled':pool,'scope':'Descriptive contextual ratios and actual online allocation; not parameter-gradient fractions or causal mediation estimates.'})
    P.save(P.OUT/'tables/main_findings.json',{'completed_models':15,'weights':cal['weights'],'metrics':{c:{k:{'mean':float(means.loc[c,k]),'sample_sd':float(sds.loc[c,k])} for k in ['top1_acc','acc3','acc5','mrr10','lexical_loss','lexical_positive_negative_margin','random_loss','margin_mean','similarity_gap_micro','inter_centroid_separation']} for c in P.CONDITIONS},
        'primary_contrasts':stats['prespecified_acc1_contrasts'],'online_all_seed_means':{c:online[(online.condition==c)&(online.scope=='all')].mean(numeric_only=True).to_dict() for c in P.CONDITIONS},
        'official_test_reads':0,'phase6_training':False,'human_review':'pending'})
    print('Phase5 evidence-linked report generated',flush=True)

if __name__=='__main__':main()
