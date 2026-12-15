"""Numerical evidence-driven consolidation, including null/adverse outcomes."""
import json
import numpy as np
import pandas as pd
import adapter as P

def mdtable(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n'
def write(name,text):(P.OUT/name).write_text(text+'\n',encoding='utf-8')

def main():
    P.registry();cal=P.read(P.OUT/'calibration.json');bankcal=P.read(P.ROOT/'Phase5_Experiments/calibration.json');stat=P.read(P.OUT/'STATISTICAL_RESULTS.json');primary=[x for x in stat['comparisons'] if x['scope']=='primary'];r=P.read(P.OUT/'resource_summary.json');glob={x['method']:x for x in P.read(P.OUT/'online_global_summary.json')};test=pd.read_csv(P.OUT/'tables/test_per_seed_metrics.csv');val=pd.read_csv(P.OUT/'tables/val_per_seed_metrics.csv');train=pd.read_csv(P.OUT/'tables/training_sampling_diagnostics.csv');intent=pd.read_csv(P.OUT/'tables/intent_subset_effects.csv');bank=pd.read_csv(P.ROOT/'Phase6_Evaluation/tables/test_metrics_per_seed.csv');bankstats=P.read(P.ROOT/'Phase6_Evaluation/FINAL_STATISTICAL_RESULTS.json');history=P.read(P.ROOT/'Phase1_Audit/independent_results.json')['overlap_excluded'];integ=P.read(P.OUT/'dataset_integrity.json')
    def metrics_table(f,pop):
        rows=[]
        for m in ['tfidf','frozen']+P.METHODS:
            g=f[(f.population==pop)&(f.method==m)];values=[]
            for metric in ['acc1','acc3','acc5','mrr10','macro_intent_accuracy']:
                factor=1 if metric=='mrr10' else 100;v=g[metric]*factor
                values.append(f'{v.mean():.4f}'+(f' ± {v.std(ddof=1):.4f}' if len(g)==5 else ' (single)'))
            rows.append([P.LABELS[m],*values])
        return mdtable(['Method','Acc1%','Acc3%','Acc5%','MRR10','Macro Acc1%'],rows)
    mainq=test[test.population=='duplicate_excluded'];local=[]
    for m in P.METHODS:
        g=mainq[mainq.method==m];local.append([P.LABELS[m],*[f'{g[k].mean():.6f}' for k in ['lexical_panel_loss','lexical_panel_margin','random_panel_loss','retrieval_margin_mean']]])
    localtable=mdtable(['Method','Unweighted hard loss↓','Hard margin↑','Random-panel loss↓','Index margin↑'],local)
    sttable=mdtable(['Contrast','Mean±seed SD(pp)','Unadjusted queryCI95(pp)','Raw p','Holm3 p'],[[x['id']+': '+P.LABELS[x['left']]+'−'+P.LABELS[x['right']],f"{x['mean_difference_pp']:+.4f}±{x['paired_seed_sample_sd_pp']:.4f}",str([round(v,4) for v in x['ci95_unadjusted_pp']]),f"{x['randomization_p']:.8f}",f"{x['holm_adjusted_p_three_primary']:.8f}"] for x in primary])
    sig=[x['id'] for x in primary if x['holm_adjusted_p_three_primary']<.05]
    c1,c2,c3=primary
    if all(x['mean_difference_pp']>0 and x['holm_adjusted_p_three_primary']<.05 for x in [c2,c3]):weightclaim='本次CLINC150相对两个匹配控制的Acc1均改善且通过Holm3；这是第二数据集上的程序复现证据，仍不是普适性或唯一机制证明。'
    else:weightclaim='CLINC150没有同时提供“SBCL显著优于两个匹配控制”的证据，不能把Banking77的完整改进模式直接推广；应逐项保留效应方向、CI及不显著/不利结果。'
    direction='与Banking77原始结果同向' if c1['mean_difference_pp']<0 else '与Banking77原始结果方向相反' if c1['mean_difference_pp']>0 else '均值为零'
    def mean(method,key):return float(mainq[mainq.method==method][key].mean())
    bh=pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m01_hardness_per_seed.csv');bd=pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m02_intent_sampling.csv')
    crossdiscussion=f'''本次最重要的泛化边界：C1方向相反且通过Holm；C2未检测到SBCL相对Vanilla的Acc1提升（也不是等效证明），C3仍支持SBCL优于初始化mass匹配Uniform。因此“固定源加权优于两个匹配控制”的Banking77模式未完整复现。
Lexical的共同hard loss={mean('lexical','lexical_panel_loss'):.6f}低于Random={mean('random','lexical_panel_loss'):.6f}，且主Acc1更高，但Acc3/5低于Random；不能说所有全局指标都改善。SBCL hard loss相对Vanilla从{mean('vanilla','lexical_panel_loss'):.6f}升至{mean('sbcl','lexical_panel_loss'):.6f}，本次没有Acc1恢复收益；其MRR={mean('sbcl','mrr10'):.6f}又高于Vanilla={mean('vanilla','mrr10'):.6f}（次要描述性），所以也不能笼统说SBCL所有全局指标均失败。SBCL index margin={mean('sbcl','retrieval_margin_mean'):.6f}低于Vanilla={mean('vanilla','retrieval_margin_mean'):.6f}，margin同样不是准确率/MRR的通用替代。
Vanilla actualonline hard份额{glob['vanilla']['pooled_hard_fraction']*100:.3f}%仍高度占优，且其Acc1点均值高于Random；这与本次Lexical正式C1收益一起限制了“hard-source概率占优必然有害”的解释，不是证明某种新的单一因果机制。
可观测差异：CLINC Lexical Frozen negative cosine={train[train.sampling=='lexical'].negative_cosine_mean.mean():.6f}，Bank历史={bh[(bh.arm=='lexical')&(bh.metric=='semantic_similarity')]['mean'].mean():.6f}；Random分别={train[train.sampling=='random'].negative_cosine_mean.mean():.6f}/{bh[(bh.arm=='random')&(bh.metric=='semantic_similarity')]['mean'].mean():.6f}。CLINC Lexical anchor-intent normalized entropy={train[train.sampling=='lexical'].anchor_intent_normalized_entropy_mean.mean():.6f}，Bank={bd[bd.arm=='lexical'].groupby('seed').normalized_entropy.mean().mean():.6f}。绝对语义相似度更低、标签采样更集中、intent数/支持量/index大小及文本均同时不同；这些是描述性候选解释，不能孤立归因。低diversity也未阻止本次主Acc1收益。
'''
    online=mdtable(['Method','Hard count%','Frozen pooled hard%','Online pooled hard%','Online tuple-mean hard%','Online negative mass'],[[P.LABELS[m],{'random':0,'lexical':100}.get(m,50),f"{cal['diagnostics'][m]['hard_fraction_pooled']*100:.3f}" if m in cal['diagnostics'] else ('0' if m=='random' else '100'),f"{glob[m]['pooled_hard_fraction']*100:.3f}",f"{glob[m]['mean_tuple_fraction']*100:.3f}",f"{glob[m]['mean_negative_mass']:.6f}"] for m in P.METHODS])
    perseed='\n'.join(x['id']+' per-seed pp (13,29,43,71,101): '+', '.join(f'{v:+.4f}' for v in x['per_seed_differences_pp'].values()) for x in primary)
    cd=pd.read_csv(P.OUT/'tables/calibration_dataset_diagnostics.csv');initial=mdtable(['Dataset','Frozen positive cosine','Frozen hard cosine','Frozen random cosine','SourceLSE gap mean','SBCL Cov(m,rho)'],[[x.dataset,*[f'{getattr(x,k):.6f}' for k in ['positive_cosine_mean','hard_cosine_mean','random_cosine_mean','source_lse_gap_mean','cov_mass_fraction']]] for x in cd[cd.condition=='sbcl'].itertuples()])
    sampling=mdtable(['Sampling','Frozen negative cosine','Anchor-intent normalized entropy','Effective negative intents'],[[arm,*[f'{g[k].mean():.6f}±{g[k].std(ddof=1):.6f}' for k in ['negative_cosine_mean','anchor_intent_normalized_entropy_mean','anchor_intent_effective_intents_mean']]] for arm,g in train.groupby('sampling')])
    rob=[]
    for x in primary:
        g=intent[(intent.contrast==x['id'])&intent.subset.str.startswith('intent:')];assert len(g)==150
        rob.append(f"{x['id']}:150intents中平均效应正{int((g.mean_difference_pp>0).sum())}、负{int((g.mean_difference_pp<0).sum())}、零{int((g.mean_difference_pp==0).sum())}；五seed全正{int((g.positive_seeds==5).sum())}、全负{int((g.negative_seeds==5).sum())}。")
    eval_seconds=sum(P.read(P.OUT/f'evaluation/{s}/COMPLETION.json')['evaluation_seconds'] for s in ['val','test'])
    summary=f'''# Phase6A CLINC150：执行与科学审查总结

完成25/25新完整拟合，以及validation/test各25trained+Frozen/TFIDF=27systems的评估。全部配置在模型结果前冻结；所有验证完成、检查点SHA冻结后才开启test。没有根据val/test选方法、改权重、重训、缩减预算、实现Adaptive或第二encoder。Banking77结果/源代码/环境保持不变。本轮研究的是训练/校准程序在第二数据集上的适用性，不是zero-shot模型迁移。

## 数据与预检
官方CLINC仓库revision `{integ['revision']}`，data_full.json SHA `{integ['sha256']['data_full.json']}`；CC BY3.0上游LICENSE保留。仅150in-scope，15000/3000/4500，每类100/20/30；OOS100/100/1000不参与。三个split内部均无规范化重复/同文异标，train-val有3组重叠（其中2组标签冲突）、train-test有2组重叠（均标签冲突）；保留官方标签，不把它扩展成语义false-negative污染率。固定train15000index不删，主val2997/test4498排除所有重叠query，完整集另报。训练/TFIDF/mining/calibration仅train。8项预检通过，完整元组eligibility/RNG/CDEidentity、独立校准/梯度/源mask/缓存拒绝/heldout访问守卫均检查。

## 官方test主结果：4498，五seed均值±样本SD
{metrics_table(test,'duplicate_excluded')}
## 官方完整test：4500
{metrics_table(test,'complete')}
## 验证主集：2997（描述性，无选择）
{metrics_table(val,'duplicate_excluded')}
## 三项预设主test Acc1比较
{sttable}
{perseed}

10000sign/10000bootstrap、seed7607原交错规则，query保留五个拟合模型的配对结果；CI未校正，Holm仅三项Acc1主family。CI条件于这五对模型，不是训练seed总体区间。通过Holm.05的对比：{', '.join(sig) if sig else '无'}。{weightclaim} Lexical−Random{direction}；两数据集应分别报告，不强迫共同因果解释。Random其他比较/完整集/其他终点均描述性，不作等效或非劣效。

## 跨数据集结论与反证
{crossdiscussion}

## 局部与全局：同一训练候选构造面板
{localtable}
必须并列查看所有局部指标和Acc1/MRR，不能从较低hard loss自动推出全局质量更高。面板是构造诊断，非自然难query总体；其loss原始UNWEIGHTED，所有encoder用相同positive/negative IDs，非各模型自己的训练loss。TFIDF行的诊断loss为其cosine分数在同tau下的数值基线，不是神经模型拟合目标。

## 抽样、概率与漂移
{sampling}
{online}
{initial}
两数据集校准root依赖完整source/positive logits分布及negative-mass加权，而非一个平均hardness；上述分布汇总为描述性解释候选，不是孤立数据集因素或性能中介的因果检验。
SBCL训练内精确权重wh={cal['weights']['sbcl'][0]!r},wr={cal['weights']['sbcl'][1]!r}；Uniform c={cal['weights']['uniform'][0]!r}。全150000Frozen训练元组targetpooledhard50%，初始SBCL/Uniform均值negative mass={cal['diagnostics']['sbcl']['negative_mass_mean']:.9f}；残差{cal['hard_fraction_residual']!r}/{cal['uniform_negative_mass_residual']!r}。Frozen SBCL per-tuple fraction均值仅{cal['diagnostics']['sbcl']['hard_fraction_per_tuple_mean']*100:.3f}%，因此“balance”必须指定pooled口径。
实际online SBCL pooled={glob['sbcl']['pooled_hard_fraction']*100:.3f}%，tuple平均={glob['sbcl']['mean_tuple_fraction']*100:.3f}%。固定weights不保证持续50/50；校准FP32eval与实际BF16/dropout/演化表示/聚合口径同时不同，本轮没有匹配CLINC模式探针，不能拆分各原因或说drift导致性能。概率/logit系数不是参数梯度贡献；不存在“50%已证最优”的结论。

## Query/intent稳健性
{' '.join(rob)}
全部query的五seedwins/losses、bothwrong/correct、marginchanges、TFIDF成功/失败和150intent support已保存。均为描述性；案例按冻结最大exclusive-seedcount→最小ID，含失败/bothwrong，不用于intent-specific selection或humanambiguity标签。

## 成本、限制与交付
25×1876={r['updates_total']}updates，每模型30000anchor/120000negative draws；训练loop合计{r['training_loop_seconds']:.3f}s={r['training_loop_seconds']/60:.2f}min，完整attempt合计{r['attempt_seconds']/60:.2f}min，validation/test评估记录合计{eval_seconds:.2f}s。峰值allocated/reserved {r['peak_allocated_GiB']:.3f}/{r['peak_reserved_GiB']:.3f}GiB。计时包括instrumentation/epochwrites，非isolatedGPUkernel时间。资源表保留真实日志与每seed明细。
仍只有两个intent数据集、单MiniLM、每dataset固定预算、五seed；index大小15000/9000、意图数150/77、文本/标签结构不同，不是孤立dataset因素的因果实验。CLINC共享Torch s而Banking77历史arm policy不同；Random contextualcontrol不能同历史cohort混为一组。Uniform仅初始均值mass匹配，不是全程控制；人工语义审查未完成。另有全量和排重结果，不能事后挑选有利population。
材料包括冻结协议/registry、数据/校准provenance、训练/评估manifest、perseed/aggregate/统计、跨数据集矩阵与六组320dpiPNG/vectorPDF。团队人工科学审查待完成。没有PPT或最终报告；停止在Phase6A。

数据引用：[Larson等,2019,EMNLP-IJCNLP](https://aclanthology.org/D19-1131/)，[官方仓库固定revision](https://github.com/clinc/oos-eval/tree/{integ['revision']})及附LICENSE。AI辅助/流程归因：Codex协助；scientific-writing/scientific-visualization流程参考[Kassis等,2026](https://doi.org/10.48550/arXiv.2609.00065)，不作为经验结果证据。
'''
    write('PHASE6A_SUMMARY.md',summary)
    caltext='# CLINC150 training-only calibration\n\nExact Phase5 float64root functions reused; no Banking77weighttransfer. All150000fixedMixedtuples (5seeds×2epochs×15000anchors); positive1,wh+wr2,pooledhardtarget.5.\n\n'+json.dumps(cal,indent=2)+'\n\nInitialization mean-mass matching does not equate per-tuple mass distributions, source fractions or actual online trajectories. wh+wr2 is a scale convention, not continuousprobabilitybalance.\n\n'+online
    write('CALIBRATION_REPORT.md',caltext+'\n'+initial+'\nSourcefraction sigmoid(log(wh/wr)+logH−logR); pooled=E(rho)+Cov(m,rho)/E(m). Positive cancels per-tuple conditional ratio but changes pooled mass weights. Full distributions, not mean cosine alone, determine the root.\n')
    cross=[]
    for name,bval,cval,qual in [
        ('Lexical−Random Acc1',f"{history['mean_diff_pp']:+.4f}pp (historical overlap-excluded3073,secondary)",f"{c1['mean_difference_pp']:+.4f}pp; Holm3={c1['holm_adjusted_p_three_primary']:.6g}",'Historical Bank primary was full3080; Torch armseedpolicy differs; CLINC allTorch s; queryconditional, not universaldirection'),
        ('SBCL−Vanilla Acc1','+0.9112pp; Holm2=.00019998',f"{c2['mean_difference_pp']:+.4f}pp; Holm3={c2['holm_adjusted_p_three_primary']:.6g}",'Separate datasets/families; no pooling query outcomes'),
        ('SBCL−Uniform Acc1','+1.0348pp; Holm2=.00019998',f"{c3['mean_difference_pp']:+.4f}pp; Holm3={c3['holm_adjusted_p_three_primary']:.6g}",'Only initial mean-mass matched, online dynamics differ'),
        ('Local–global', 'Vanilla/SBCL/Random hardloss .542886/.822708/1.087549', '; '.join(P.LABELS[m]+f" loss={mainq[mainq.method==m].lexical_panel_loss.mean():.5f},Acc1={mainq[mainq.method==m].acc1.mean()*100:.3f}%" for m in ['vanilla','sbcl','random']),'Constructed shared hardpanel within each dataset; not naturalhardpopulation or identical tasks acrossdatasets'),
        ('Count versus mass','Mixed count50%; online pooled84.725%',f"Mixed count50%;online pooled{glob['vanilla']['pooled_hard_fraction']*100:.3f}%",'Actual optimizedforward probabilities, not parametergradient fractions'),
        ('SBCL calibration',f"wh={bankcal['weights']['sbcl'][0]:.9f},c={bankcal['weights']['uniform'][0]:.9f}",f"wh={cal['weights']['sbcl'][0]:.9f},c={cal['weights']['uniform'][0]:.9f}",'Procedure reused; dataset-specific train-only weights'),
        ('SBCL allocation','Init pooled50%,tuple49.806%;online pooled28.680%,tuple39.676%',f"Init pooled50%,tuple{cal['diagnostics']['sbcl']['hard_fraction_per_tuple_mean']*100:.3f}%;online pooled{glob['sbcl']['pooled_hard_fraction']*100:.3f}%,tuple{glob['sbcl']['mean_tuple_fraction']*100:.3f}%",'Aggregation/mode/representation differ; no CLINC matched modeprobe or performancecausation')]:cross.append({'claim':name,'Banking77':bval,'CLINC150':cval,'scope_and_qualification':qual})
    P.table('tables/cross_dataset_evidence.csv',cross);write('CROSS_DATASET_EVIDENCE_MATRIX.md','# Cross-dataset evidence matrix\n\n'+mdtable(['Question','Banking77','CLINC150','Qualification'],[[x[k] for k in ['claim','Banking77','CLINC150','scope_and_qualification']] for x in cross])+'\n'+weightclaim+'\n'+sampling+'\nHardness/diversity/intentcount/text differences are observable explanatory candidates, not isolated causal mediators. No forced common mechanism; no false-negative contamination claim.\n')
    with (P.OUT/'CROSS_DATASET_EVIDENCE_MATRIX.md').open('a',encoding='utf-8') as f:f.write('\n## Outcome-specific interpretation\n\n'+crossdiscussion)
    sources=['STATISTICAL_RESULTS.json','calibration.json','dataset_integrity.json','online_global_summary.json','tables/test_per_seed_metrics.csv','tables/training_sampling_diagnostics.csv','tables/cross_dataset_evidence.csv','tables/calibration_dataset_diagnostics.csv']
    P.save(P.OUT/'scientific_evidence_manifest.json',{'claims':cross,'sources':{s:P.I.sha256(P.OUT/s) for s in sources},'report_source_sha256':P.I.sha256(__file__),'human_scientific_review':'pending','interpretation':weightclaim})
    P.save(P.OUT/'execution_summary.json',{'training_runs':25,'evaluated_systems_per_split':27,'primary_test_queries':4498,'primary_validation_queries':2997,'primary_contrasts':primary,'resources':r,'evaluation_seconds':eval_seconds,'weights':cal['weights'],'online_global':glob,'source_weight_interpretation':weightclaim,'new_encoder_or_adaptive_or_search':False})

if __name__=='__main__':main()
