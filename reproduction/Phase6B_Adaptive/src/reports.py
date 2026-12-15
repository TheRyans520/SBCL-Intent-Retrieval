"""Evidence-motivated interpretation; retain null results and local costs."""
import numpy as np
import pandas as pd
import adapter as P
def md(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n'
def write(name,text):(P.OUT/name).write_text(text+'\n',encoding='utf-8')
def main():
    P.registry();f=pd.read_csv(P.OUT/'tables/all_context_per_seed_metrics.csv');stats=P.read(P.OUT/'STATISTICAL_RESULTS.json')['comparisons'];online=P.read(P.OUT/'ONLINE_GLOBAL_SUMMARY.json');resources=P.read(P.OUT/'RESOURCE_SUMMARY.json');scope=pd.read_csv(P.OUT/'tables/online_scopes_per_seed.csv');hist=pd.read_csv(P.OUT/'tables/dynamic_weight_histograms.csv')
    def means(m,k):return float(f[f.condition==m][k].mean())
    methods=['original_random','restricted_random','hard25','vanilla','fixed',*P.CONDITIONS];rows=[]
    for m in methods:
        g=f[f.condition==m];rows.append([P.LABELS[m],*[f"{g[k].mean()*scale:.4f}±{g[k].std(ddof=1)*scale:.4f}" for k,scale in [('top1_acc',100),('acc3',100),('acc5',100),('mrr10',1)]], 'new' if m in P.CONDITIONS else 'reused'])
    perf=md(['Method','Acc1%','Acc3%','Acc5%','MRR10','Fit cohort'],rows)
    statistical=md(['Contrast','Mean±seedSD(pp)','Unadjusted query95%CI(pp)','Rawp','Holm4p'],[[r['id']+' '+P.LABELS[r['left']]+'−'+P.LABELS[r['right']],f"{r['mean_difference_pp']:+.4f}±{r['paired_seed_sample_sd_pp']:.4f}",str([round(x,4) for x in r['ci95_unadjusted_pp']]),f"{r['randomization_p']:.8f}",f"{r['holm_adjusted_p_four_primary']:.8f}"] for r in stats])
    local=md(['Method','Hardloss↓','Hardmargin↑','Randompanel loss↓','Indexmargin↑','Compactnessmacro','Centroidseparation'],[[P.LABELS[m],*[f'{means(m,k):.6f}' for k in ['lexical_loss','lexical_positive_negative_margin','random_loss','margin_mean','compactness_macro','inter_centroid_separation']]] for m in methods])
    alloc=md(['Condition','Onlinepooledhard%','Onlinetuplemean%','Negative mass','Max targeterror','Max logBerror','Max same-inputmasserror','Max same-inputlosserror'],[[P.LABELS[r['condition']],f"{r['pooled_hard_fraction']*100:.5f}",f"{r['tuple_mean_hard_fraction']*100:.5f}",f"{r['negative_mass']:.7f}",f"{r['target_deviation_max_abs']:.3g}",f"{r['partition_error_max_abs']:.3g}",f"{r['same_input_mass_error_max_abs']:.3g}",f"{r['same_input_loss_error_max_abs']:.3g}"] for r in online])
    ranges=md(['Condition','Hardweight min–max','Randomweight min–max'],[[P.LABELS[m],f'{g.weight_hard_min.min():.6g}–{g.weight_hard_max.max():.6g}',f'{g.weight_random_min.min():.6g}–{g.weight_random_max.max():.6g}'] for m,g in scope[scope.scope=='all'].groupby('condition')])
    positive=[r for r in stats[:2] if r['mean_difference_pp']>0 and r['holm_adjusted_p_four_primary']<.05]
    favorable=[r for r in stats[:2] if r['mean_difference_pp']>0]
    if positive:conclusion='存在相对Fixed的正向且Holm后显著Acc1结果，但仍需结合对应DynamicUniform比较及局部代价；它只支持已探索验证集上的后续研究信号。'
    elif favorable:conclusion='存在相对Fixed的正向点均值，但没有Holm后显著提升；不作确认性改进或等效结论，继续保留FixedSBCL为既有工作方法。'
    else:conclusion='两个adaptive条件均未提高相对Fixed的Acc1点均值，保留FixedSBCL为既有工作方法；目标命中不等于检索效用，不自动搜索其他target。'
    per='\n'.join(r['id']+' seed13/29/43/71/101差值(pp)：'+', '.join(f'{v:+.4f}' for v in r['per_seed_differences_pp'].values()) for r in stats)
    tradeoff='\n'.join(f"{P.LABELS[m]}相对Fixed：Acc1 {100*(means(m,'top1_acc')-means('fixed','top1_acc')):+.4f}pp，hard loss变化{means(m,'lexical_loss')-means('fixed','lexical_loss'):+.6f}（正值为退步），hard margin变化{means(m,'lexical_positive_negative_margin')-means('fixed','lexical_positive_negative_margin'):+.6f}，full-index margin变化{means(m,'margin_mean')-means('fixed','margin_mean'):+.6f}。" for m in ['adaptive30','adaptive50'])
    text=f'''# Phase6B：停止梯度动态源重加权审查总结

15/15新完整训练完成（Adaptive30/Adaptive50/DynamicUniform×五seed），每模型1126updates/18000anchors/72000negative draws；另复用25个既有验证参考模型，绝不计为新fit。训练前12项预检通过，包括同tuple/init/nonloss、log-domain数值、分区/前向loss等值、解析梯度、未detach时的反例、极端有效logits、resume和真实GPU/BF16日志开关参数/loss/RNG一致性。一次12step GPU临时smoke不发布outcomecheckpoint，成本单独记录。所有配置/四主比较在完整fit前冻结，没有官方test评估或测试数据/预测文件读取；仅读取用户指定背景总结。Banking77/CLINC150既有实验和环境保留。

## 方法及可解释边界
当前同一forward计算detachedlogH/logR，logB使用原始全精度Fixed SBCL wh0={P.REF[0]!r},wr0={P.REF[1]!r}；按rho.3/.5分配B或用统一c=B/(H+R)。positive1，无sumweights2限制，无clipping/schedule/target搜索或额外随机forward。稳定FP32logsumexp/logweights；作为停止梯度更新规则，不能按完整weight生成表达式普通求导。相同输入上的forwardloss相等而logit梯度不同是预定设计，不是矛盾。
配分函数匹配是**within-forward反事实控制**。模型走上不同轨迹后，实际负例mass/loss可以不同；不能声称全训练轨迹mass已经受控。概率/解析logit系数不是参数梯度贡献。方法方程详见METHOD_SPECIFICATION.md。

## Banking77已探索validation1003，五seed均值±样本SD
{perf}
## 四项预设主Acc1比较
{statistical}
{per}

10000pairedqueryrandomization/10000bootstrap，seed7607原交错规则，query保留五个拟合模型结果；CI未校正且条件于这些fits，不是seed总体CI，Holm仅四个主Acc1比较。未校正CI不跨零但Holmp未过.05可以同时成立，不应混用两种校正口径。验证集已有多轮探索，不是独立确认/泛化；不显著不是等效。{conclusion}

## 原始UNWEIGHTED共同面板与原生384D几何
{local}
{tradeoff}
本次两个adaptive条件的hard margin虽更高，hard loss和Acc1点均值却不优于Fixed，因此不能把一个局部margin改善包装成完整的有益local–global折中。DynamicUniform的hard loss比两adaptive更低，也需保留这种局部指标分歧；四主比较没有提供adaptive显著优于DynamicUniform的证据。
两adaptive的centroid separation为{means('adaptive30','inter_centroid_separation'):.6f}/{means('adaptive50','inter_centroid_separation'):.6f}，高于Fixed的{means('fixed','inter_centroid_separation'):.6f}，但Acc1更低；平均几何分离也不是检索效用的充分条件。这不是几何变化导致性能变化的因果证明。
局部loss/margin、全索引margin、Acc1/MRR与几何需并列看，compactness不是质量替代。所有模型用同一Phase3候选ID；不是各模型自己的训练loss，也不是自然难query总体。新旧参考cohort/RNG定义明确，Random/Hard25和局部结果纯描述性，不增设显著性family。

## 实际优化forward：目标、匹配残差与weight范围
{alloc}
{ranges}
等价原始权重最大可达{scope.weight_random_max.max():.6g}；代码始终在log-domain运算，没有用裁剪隐藏极端值，所有记录与最终状态有限。大权重并不等于大参数梯度，也未证明它是性能下降原因。DynamicUniform保持每tuple的原始H/(H+R)，不要求跨tuple的pooledfraction等于Vanilla或Fixed轨迹。
全部1126rows/模型保存targetdeviation最大值；adaptive每tuple目标保持，因而任意anchor加权pooled也保持。DynamicUniform的目标是当前原始H/(H+R)，不是固定30/50%。配分函数/负例mass/前向loss对同输入Fixed参照的逐tuple残差最大值均保留，未以逐update平均掩盖违例。
globalweight分布用真实tuplelogweighthistcounts（[-16,48]单位logbin加under/overflow），各source/condition90000tuples；精确全局min/max由update极值取得，不能把每update分位数平均当globalquantile。under/overflow总计{int(hist[hist.bin.isin([0,65])]['count'].sum())}，没有裁剪。跨轨迹negative mass差异是真实结果，不是同输入匹配失败。

## 查询与意图
四对比全部bothcorrect/bothwrong/leftonly/rightonly、五seed查询变化、marginchanges、固定TFIDF成功/失败与77intent支持量均保存。均描述性；没有逐intent模型选择或humanfalse-negative推断。训练tuple/positive/source顺序和共享Torch s未更改，所有适应只在detachedloss系数中。

## 成本、限制与交付
15×1126={resources['updates']}updates。训练loop {resources['training_loop_seconds']:.3f}s={resources['training_loop_seconds']/60:.2f}min；完整attempt {resources['attempt_seconds']/60:.2f}min；validation模型评估记录 {resources['validation_seconds']:.2f}s；峰值allocated/reserved {resources['peak_allocated_GiB']:.3f}/{resources['peak_reserved_GiB']:.3f}GiB。计时含instrumentation/epochwrites，非profiler-isolatedkernel时间；GPUsmoke额外{resources['smoke']['seconds']:.2f}s/{resources['smoke']['disposable_optimizer_steps']}steps。
单dataset/encoder/budget、五seed、已探索validation、两个预定targets、同输入而非轨迹mass控制；不证明50%最优或概率失衡必然有害，不把local关联/几何写成唯一机制。Banking77/CLINC150既有结果保留，本轮未重新分析或访问原始测试数据/预测文件；没有外部泛化证明、SOTA/文献新颖或等效声明。
交付协议/method/source/tests、全perseed与四项统计、compactonline、五组320dpiPNG/vectorPDF和Phase6C建议。团队人工科学审查待完成；到Phase6B停止，不自动test/tune/retrain/新targets/PPT/最终报告。
AI/工具归因：Codex协助，scientific-writing/scientific-visualization流程参考[Kassis等,2026](https://doi.org/10.48550/arXiv.2609.00065)，仅工作流引用，不是本实验机制证据。
'''
    write('PHASE6B_SUMMARY.md',text)
    recommend=f'''# Phase6C recommendation — design only

{conclusion}

当前没有Phase6C执行授权。先团队科学复核四主比较、所有seed、local/global代价及within-forward控制边界。{'若复核后值得外部评估，应将候选条件、比较family、现有finalcheckpointSHA或新dataset完整训练计划、所有seed、指标/重复政策及停止准则另行冻结，再请求新授权；不在本轮访问任何test。' if positive or favorable else '当前不建议自动扩大target搜索；保留Fixed作为既有工作方法，负结果进入研究叙事。未来若有独立科学假设，可另行注册，不根据不利seed自动重训。'}
外部评估不是把已反复使用的Banking77test重新称作盲测；CLINC也已有Phase6A结果。若将来使用这些既有benchmark，必须明确为冻结方法跟进，不能宣称untouchedconfirmation。若用新数据集，应train-only重建合法tuple/calibration、保持拟合协议，先注册所需预算/模型数/主要比较；不得擅自进行新训练。50%目标未证明最优，.30/.50不是hyperparametersearch获胜选择；如果选择未来候选，选择依据和多重性需透明披露。
停止于Phase6B：这里只是建议，没有实现/评估Phase6C、额外targets、slides或finalreport。
'''
    write('PHASE6C_RECOMMENDATION.md',recommend)
    P.save(P.OUT/'scientific_evidence_manifest.json',{'interpretation':conclusion,'claims':['targetachievement','within-forwardBmatchingandstopgradientredistribution','globalFixedcomparison','dynamicUniformcomparison','local-globalcosts','generalizationlimitations'],'sources':{s:P.I.sha256(P.OUT/s) for s in ['STATISTICAL_RESULTS.json','ONLINE_GLOBAL_SUMMARY.json','tables/all_context_per_seed_metrics.csv','tables/online_scopes_per_seed.csv','tables/dynamic_weight_histograms.csv']},'report_source_sha256':P.I.sha256(__file__),'human_scientific_review':'pending'})
    P.save(P.OUT/'execution_summary.json',{'full_fits':15,'new_validation_evaluations':15,'reused_validation_fits':25,'official_test_evaluations':0,'primary_contrasts':stats,'online_global':online,'resources':resources,'interpretation':conclusion,'phase6c_executed':False})
if __name__=='__main__':main()
