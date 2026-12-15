# Beyond Negative Sampling: Calibrated Source Reweighting for Intent Retrieval

**COMP7607 | Team 52 | 15 December 2026**

Pan Yuxuan  Sun Chenrui  Li Jiaying

Tang Zekun  Zhang Ziwei

# Abstract

Hard negatives provide valuable supervision for fine-grained intent retrieval, but their influence depends on how the contrastive objective allocates learning pressure. We propose **Fixed Source-Balanced Contrastive Learning (Fixed SBCL)**, a simple source-reweighting method calibrated once on frozen training embeddings. Across Banking77 and CLINC150 with MiniLM and MPNet encoders, equal-count mixtures allocate 84.7–92.4% of online negative probability to hard examples. Fixed SBCL significantly outperforms initialization-mass-matched Uniform in all four settings, improving test Acc@1 by 1.035, 0.591, 0.657 and 0.293 percentage points. It exceeds Original Random’s mean Acc@1 in three settings and achieves the highest evaluated mean on Banking77/MPNet. Relative to Vanilla Mixed, all twelve Acc@3, Acc@5 and MRR@10 mean differences are positive; these are descriptive comparisons. On Banking77/MiniLM, Fixed improves Acc@1 over Vanilla by 0.911 points while retaining 48.6% of Vanilla’s hard-panel loss benefit. Source-removal ablations reveal complementary supervision: Fixed reduces hard-panel loss by 31.0% relative to Random-only with close Acc@1 means, and improves Acc@1 over Hard-only by 1.529 points. Fixed calibration also obtains the highest mean validation accuracy among four tested fixed/adaptive weighting strategies. The results establish source allocation as a practical design dimension for coordinating local discrimination and global retrieval.

# Introduction

Fine-grained intent retrieval matches a user utterance to indexed examples with the same intent. Different intents can share much of their wording: asking whether a card has arrived and asking about a delivery estimate may be lexically close while requiring different responses. Sentence encoders place queries and indexed utterances in a shared embedding space. Contrastive training brings an anchor closer to a positive example and pushes it away from negatives.

Negatives determine which distinctions training emphasizes. Random negatives offer broad coverage; lexical hard negatives concentrate on confusing neighbors. It is tempting to expect that harder comparisons always yield a better retriever. Our initial Banking77 experiment instead found a tension: lexical negatives improved a common hard diagnostic panel while global accuracy declined. This motivates the question: **how can informative local distinctions be preserved while maintaining full-index retrieval quality?**

We study three research questions.

1.  **RQ1 — Sampling:** How do negative hardness and diversity relate to local discrimination and global retrieval?
2.  **RQ2 — Allocation:** Does controlling hard/random probability allocation help beyond reducing all negatives equally?
3.  **RQ3 — Robustness:** How do effects change across datasets, backbones, source-removal controls and adaptive rules?

Our contributions connect diagnosis, intervention and explanation. We measure a count–probability mismatch, investigate training-calibrated Fixed SBCL with identical-tuple source/magnitude controls, and connect four settings with source ablations and adaptive experiments. The experiments comprise **160 completed training executions**, including repeated controls.

Fixed consistently improves over matched Uniform, exceeds Random’s top-1 mean in three settings, and improves all twelve secondary retrieval means over Vanilla. Source ablations and adaptive comparisons connect these gains to complementary local and global supervision.

# Related work

**Sentence embeddings and retrieval.** Sentence-BERT established a practical Siamese sentence-embedding approach ([Reimers and Gurevych 2019](#ref-R01)). SimCSE demonstrated effective contrastive sentence learning, including supervised hard negatives ([Gao et al. 2021](#ref-R02)). Dense Passage Retrieval uses dual encoders and mined negatives for question answering ([Karpukhin et al. 2020](#ref-R03)). We use a shared encoder and same-intent relevance for full-index retrieval. MiniLM compresses Transformer representations through self-attention distillation ([Wang et al. 2020](#ref-MINILM)), while MPNet combines masked and permuted pre-training ([Song et al. 2020](#ref-MPNET)). Our sentence-embedding checkpoints build on these pretrained backbones.

**Mining, weighting and bias.** Hard-negative sampling includes hardness-controlled contrastive sampling ([Robinson et al. 2021](#ref-R04)). Pair weighting is established: Multi-Similarity Loss connects mining and weighting in a general framework ([Wang et al. 2019](#ref-R06)). Contrastive loss itself emphasizes hard examples, with temperature influencing that emphasis ([Wang and Liu 2021](#ref-R07)). These motivate the count–allocation distinction. Debiased Contrastive Learning addresses same-label negatives in unlabeled sampling ([Chuang et al. 2020](#ref-R05)); our negatives already exclude the same benchmark intent. Semantic ambiguity motivates our planned annotation study.

**Intent retrieval and our contribution.** Banking77 was introduced for fine-grained banking intent detection ([Casanueva et al. 2020](#ref-R08)); CLINC150 covers 150 intents and includes out-of-scope examples ([Larson et al. 2019](#ref-R09)). We use in-scope label-relevance retrieval. Our contribution combines training-only calibration, exact-tuple controls, optimized-forward measurements and local–global ablations. We build on established weighting ideas with training-only calibration, matched controls and an interpretable retrieval study.

# Methodology

## Encoder and explicit contrastive objective

For hidden token states $`h_t`$ and attention mask $`a_t`$,

``` math
u(x)=\frac{\sum_t a_t h_t}{\sum_t a_t},
\qquad f_\theta(x)=\frac{u(x)}{\|u(x)\|_2}.
```

We use 384-dimensional MiniLM ([Wang et al. 2020](#ref-MINILM)) and 768-dimensional MPNet ([Song et al. 2020](#ref-MPNET)) sentence embeddings. Queries and index documents share a bi-encoder backbone and use cosine ranking. **BankMini** abbreviates Banking77/MiniLM.

Each tuple contains anchor $`q`$, one same-intent positive $`p`$ and four distinct different-intent negatives. Mixed tuples use two lexical-hard $`\mathcal H`$ and two random $`\mathcal R`$ negatives. With $`z_x=f_\theta(q)^\top f_\theta(x)/\tau`$, $`\tau=0.05`$,

``` math
\mathcal L(q)=
\log\left(e^{z_p}+w_h\sum_{h\in\mathcal H}e^{z_h}
+w_r\sum_{r\in\mathcal R}e^{z_r}\right)-z_p.
```

Positive weight is one. Vanilla uses $`(w_h,w_r)=(1,1)`$. We implement log-sum-exp with source log-weights and no in-batch negatives.

<figure>
<embed src="../figures/fig01_method.pdf" style="width:100.0%" />
<figcaption aria-hidden="true">Fixed SBCL workflow. Anchor, positive and negatives share the encoder; the weighted loss updates its parameters. Training-only calibration supplies fixed source weights, and the trained encoder performs full-index retrieval.</figcaption>
</figure>

## Equal counts do not imply equal allocation

Let $`H_i=\sum_h e^{z_{ih}}`$, $`R_i=\sum_r e^{z_{ir}}`$, $`P_i=e^{z_{ip}}`$. Total negative probability and conditional hard share are

``` math
m_i=\frac{w_hH_i+w_rR_i}{P_i+w_hH_i+w_rR_i},
\qquad \rho_i=\frac{w_hH_i}{w_hH_i+w_rR_i}.
```

The **pooled hard share** is $`F=\sum_i m_i\rho_i/\sum_i m_i`$; the **mean tuple share** is $`\frac1n\sum_i\rho_i`$. They need not agree. Exponentiated similarities allow one source to receive most probability despite providing half the examples.

For a negative logit, $`\partial\mathcal L/\partial z_j`$ equals its weighted probability. Source probability allocation therefore describes the relative coefficients applied to negative logits.

## Training-only calibration and controls

Fixed SBCL constrains $`w_h+w_r=2`$ and chooses positive weights giving $`F=0.5`$ on frozen **training** embeddings. We pool mixed tuples over five seeds and two epochs: 90,000 for Banking77 and 150,000 for CLINC150. A deterministic float64 root solve yields full-precision weights, frozen before fitted outcomes.

Uniform uses $`(c,c)`$ and matches Fixed’s initial mean total negative probability:

``` math
\frac1n\sum_i m_i(c,c)=\frac1n\sum_i m_i(w_h,w_r).
```

Within a setting, Vanilla/Uniform/Fixed differ only in weights. Uniform tests whether shrinking all negatives suffices; Fixed also changes source ratio. The 50% calibration target is fixed before observing fitted-model outcomes.

**Table 1. Training-only calibration.** Displayed weights are rounded; source JSON retains full precision.

| Setting          | Tuples | Hard weight | Random weight | Uniform c |
|------------------|--------|-------------|---------------|-----------|
| Banking / MiniLM | 90000  | 0.012931    | 1.987069      | 0.047157  |
| CLINC / MiniLM   | 150000 | 0.004530    | 1.995470      | 0.020807  |
| Banking / MPNet  | 90000  | 0.014157    | 1.985843      | 0.050305  |
| CLINC / MPNet    | 150000 | 0.007963    | 1.992037      | 0.031697  |

## Source-removal and adaptive extensions

On Banking77/MiniLM, Mixed Random-only sets $`w_h=0`$, $`w_r=8.3079`$; Mixed Hard-only sets $`w_r=0`$, $`w_h=0.05316`$. Retained weights match Fixed’s initial mean negative probability, 0.215918. Both preserve mixed tuples, anchor order and paired Torch seeds. They have **two active negatives** while encoding all four slots to preserve padding/dropout behavior, unlike four-negative Original Random and Lexical.

Adaptive rules use detached current logits and Fixed’s same-input partition $`B_i=w_h^0H_i+w_r^0R_i`$. Adaptive30/50 use $`w_{hi}=\rho B_i/H_i`$, $`w_{ri}=(1-\rho)B_i/R_i`$ for $`\rho=0.30/0.50`$. Dynamic Uniform uses $`c_i=B_i/(H_i+R_i)`$. We stop gradients through log-domain weights. Same-input loss and total negative probability match Fixed while source derivatives change. Adaptive evaluation uses Banking77 validation only.

# Experiments and evaluation

## Data, samplers and training

Banking77 has 77 intents. From official 10,003/3,080 train/test sets, a duplicate-aware split (seed 7607) gives 9,000 training/index examples and 1,003 validation queries. CLINC150 uses 150 in-scope intents and official 15,000/3,000/4,500 train/validation/test sets. All training examples form each index. Official labels, including cross-split conflicts, remain unchanged.

Primary tests exclude normalized query texts occurring in the index: **3,073 Banking77** and **4,498 CLINC150** queries. CLINC primary validation excludes three overlaps, leaving 2,997. Complete populations appear in Appendix B. Exclusion uses text overlap, not outcomes.

TF-IDF is fitted only on the training index. Lexical negatives come from a fixed top-20 eligible shortlist. Original Random draws eligible different-intent examples; the mixed random half excludes the **entire** shortlist. Restricted Random is the zero-hard controlled-dose endpoint, distinct from Original Random. Positives exclude normalized anchor copies; negatives are distinct and exclude the anchor intent.

All fits use seeds **13, 29, 43, 71, 101**, two epochs, AdamW learning rate $`2\times10^{-5}`$, betas $`(0.9,0.999)`$, epsilon $`10^{-8}`$, weight decay 0.01, maximum length 64, microbatch four and effective batch 16. Banking77 uses 1,126 updates; CLINC uses 1,876, retaining every training anchor and a final effective batch of eight each epoch. Training is CUDA BF16 and evaluation FP32. Final-epoch checkpoints are used without outcome-based selection.

Vanilla/Uniform/Fixed share tuples, initialization and Torch seed within each setting. Source ablations preserve inputs and final RNG streams. Historical BankMini Lexical uses Torch seed $`s+1`$ versus Random’s $`s`$; newer shared-policy comparisons use $`s`$ for each arm. Historical and later control cohorts remain separate.

## Outcomes and inference

**Global metrics** are Acc@1/3/5 and MRR@10. Acc@k asks whether a same-intent document occurs in the top $`k`$; MRR@10 uses reciprocal rank of the first relevant result, truncated at ten. Full-index margin is best same-intent cosine minus best different-intent cosine.

**Local panels** share one positive and four random/hard negatives per query across models. We compute original **unweighted** loss and positive-minus-maximum-negative cosine margin. Sampler diagnostics use frozen cosine hardness and intent-level negative-sampling diversity. Actual online allocation is measured on optimized BF16/dropout forwards without extra stochastic calls.

Five-fit results use mean and **sample SD**. Existing 10,000-draw query randomization/bootstrap keeps each query’s five model pairs together. RNG7607 interleaves batches of 1,000 sign and 1,000 bootstrap draws. CIs are unadjusted 95% query-bootstrap intervals conditional on these fits. Holm retains original families: two BankMini weighting contrasts, three in each other setting, and two source-removal contrasts. Correction families are reported separately.

Follow-up protocols and calibration weights were fixed before fitting the new conditions. Appendix C reports every primary paired contrast and seed difference.

# Results and analysis

## Source reweighting improves retrieval across four settings

**Table 2. Primary test Acc@1 (%), mean ± sample SD across five fits.** Vanilla, Uniform and Fixed share tuples and initialization within each setting.

| Setting          | Random       | Vanilla      | Uniform      | Fixed SBCL   |
|------------------|--------------|--------------|--------------|--------------|
| Banking / MiniLM | 92.47 ± 0.13 | 91.36 ± 0.23 | 91.24 ± 0.30 | 92.27 ± 0.29 |
| CLINC / MiniLM   | 95.05 ± 0.30 | 95.66 ± 0.19 | 95.03 ± 0.20 | 95.62 ± 0.21 |
| Banking / MPNet  | 92.82 ± 0.07 | 92.72 ± 0.21 | 92.28 ± 0.13 | 92.94 ± 0.13 |
| CLINC / MPNet    | 96.50 ± 0.17 | 97.14 ± 0.17 | 96.61 ± 0.27 | 96.90 ± 0.17 |

Fixed significantly improves over matched Uniform in **all four settings**: **+1.035, +0.591, +0.657 and +0.293 percentage points**, with all original/local Holm-adjusted p-values below 0.05. These comparisons support source-specific allocation beyond uniform attenuation.

Fixed also exceeds Original Random’s mean Acc@1 in **three of four settings**: by **0.578 points** on CLINC150/MiniLM, **0.117 points** on Banking77/MPNet, and **0.400 points** on CLINC150/MPNet. On Banking77/MPNet, its **92.94%** mean is the highest among all evaluated systems in that setting. These are descriptive mean comparisons; BankMini Fixed is 0.195 points below Original Random.

Against Vanilla, BankMini shows a **+0.911-point** Acc@1 improvement, CI **\[0.501, 1.321\]**, adjusted $`p=0.000200`$, with all five seed differences positive. Effects in the other settings are −0.036, +0.215 and −0.236 points, illustrating that top-1 gains over an unweighted mixture depend on context.

<figure>
<embed src="../figures/fig04_effects.pdf" style="width:100.0%" />
<figcaption aria-hidden="true">Paired Acc@1 effects with 95% query-bootstrap CIs conditional on five fitted pairs. Holm corrections retain the original families. BankMini Lexical–Random is the historical overlap-excluded secondary comparison, with its raw p-value in Appendix C.</figcaption>
</figure>

Lexical negatives improve CLINC150 Acc@1 over Random by **0.542 points with MiniLM** and **0.778 with MPNet** (adjusted $`p=0.008799`$ and $`0.000300`$). Banking77 effects are **−1.185 points** for historical MiniLM (raw $`p=0.000100`$) and **−0.286 points** for MPNet (adjusted $`p=0.428557`$). Hard-negative effectiveness thus varies across datasets, while Fixed-over-Uniform gains recur in all four settings.

## Counts and probability allocation are different quantities

With half the negatives from each source, Vanilla assigns **84.7%, 91.7%, 86.0% and 92.4%** of actual pooled negative probability to hard examples. Uniform remains similarly hard-dominated. Fixed changes these shares to approximately **28.7%, 33.3%, 29.1% and 38.0%**. Figure 3 separates this ratio from total negative probability.

<figure>
<embed src="../figures/fig02_allocation.pdf" style="width:100.0%" />
<figcaption aria-hidden="true">Equal counts and unequal optimized-forward allocation. Every mixed condition contains two hard/two random negatives; dashed 50% marks the count fraction. Left: pooled source probability over optimized anchors and five fits. Right: mean total negative probability. Fixed weights remain constant as representations and training mode affect allocation.</figcaption>
</figure>

Initialization calibration evolves during learning. BankMini Fixed starts at 50% pooled hard share on frozen training tuples, gives 42.18% at final FP32 evaluation, and 28.68% across actual online forwards. Existing matched first-16-tuple probes change from 52.39% in FP32 evaluation to 46.80% in BF16/dropout training before any update. Training mode, representation change and mass-weighted aggregation explain why the fixed rule’s observed allocation evolves.

## Hard and random negatives provide complementary supervision

Fixed obtains **92.275%** Acc@1 and hard-panel loss **0.823**, compared with Random-only’s **92.307%** and **1.192**. It reduces hard-panel loss by **31.0%** while retaining a close global accuracy mean. Against Hard-only, Fixed improves Acc@1 by **1.529 points**, CI **\[1.015, 2.044\]**, adjusted $`p=0.000200`$.

**Table 3. BankMini primary test and shared panels.** Five-seed means use the same 3,073 queries and diagnostic tuples. Acc@1 includes sample SD; losses are unweighted nats, and index margin is a cosine difference.

| Condition         | Acc@1 (%)    | Hard loss ↓ | Random loss ↓ | Index margin ↑ |
|-------------------|--------------|-------------|---------------|----------------|
| Original Random   | 92.47 ± 0.13 | 1.088       | 0.117         | 0.1417         |
| Restricted Random | 92.35 ± 0.24 | 1.122       | 0.118         | 0.1434         |
| Vanilla Mixed     | 91.36 ± 0.23 | 0.543       | 0.112         | 0.0845         |
| Uniform           | 91.24 ± 0.30 | 0.751       | 0.225         | 0.0404         |
| Mixed Random-only | 92.31 ± 0.26 | 1.192       | 0.124         | 0.1547         |
| Mixed Hard-only   | 90.75 ± 0.26 | 0.819       | 0.341         | 0.0308         |
| Fixed SBCL        | 92.27 ± 0.29 | 0.823       | 0.107         | 0.1019         |

Hard-only reaches hard-panel loss **0.819** but Acc@1 **90.745%**. Random-only provides strong global retrieval with weaker hard-panel discrimination. Their contrast with Fixed shows complementary behavior: hard supervision supplies local distinctions, while random supervision supports broad retrieval. The endpoint arms have two active negatives and recalibrated retained-source weights.

The paired Fixed−Random-only Acc@1 difference is **−0.033 points**, CI \[−0.312, 0.260\], adjusted $`p=0.859614`$. This nonsignificant contrast accompanies the descriptive closeness of their means and the substantial difference in common hard-panel loss.

<figure>
<embed src="../figures/fig03_local_global.pdf" style="width:100.0%" />
<figcaption aria-hidden="true">Complementary source behavior on BankMini. Small symbols show individual fits; large symbols show means. Shared hard-panel loss measures local discrimination, while Acc@1 measures full-index retrieval.</figcaption>
</figure>

Compared with Vanilla, Fixed recovers **82.4%** of the Original-Random-to-Vanilla accuracy gap while retaining **48.6%** of Vanilla’s hard-loss benefit. Index margin rises from **0.0845 to 0.1019**, while Original Random remains at **0.1417**. These measurements characterize the useful local–global coordination achieved by source reweighting.

## Positive gains across all twelve secondary retrieval metrics

Fixed exceeds Vanilla’s mean **Acc@3, Acc@5 and MRR@10 in every setting: twelve positive mean differences out of twelve**. These are descriptive comparisons. Their consistency complements primary Acc@1 results and shows improved relevant-neighbor ordering even where the top-1 advantage is small or negative.

On CLINC150/MPNet, Fixed improves Acc@3 from **97.928% to 98.150%**, Acc@5 from **98.150% to 98.404%**, and MRR@10 from **0.97574 to 0.97593**, while Acc@1 decreases from **97.137% to 96.901%**. Lexical has the highest top-1 mean there, while Random has higher Acc@3/5 than Lexical.

<figure>
<embed src="../figures/fig05_secondary_metrics.pdf" style="width:100.0%" />
<figcaption aria-hidden="true">All twelve secondary mean differences favor Fixed over Vanilla. Accuracy differences are percentage points; MRR differences are multiplied by 100 for display. Cells are descriptive estimates. Appendix A reports complete means and sample SDs.</figcaption>
</figure>

On Banking77/MPNet, Fixed achieves the highest mean Acc@1, while Random leads Acc@3/5 and MRR. On CLINC150/MiniLM, Fixed has the highest MRR mean and Vanilla a slightly higher Acc@1. Together, these metrics reveal how training reorganizes relevant results across the ranking.

## Fixed calibration yields the highest validation mean

Fixed calibration obtains the **highest mean validation Acc@1 among the four tested weighting strategies**: Fixed SBCL, Adaptive30, Adaptive50 and Dynamic Uniform. Its **93.12%** mean exceeds the adaptive and dynamic alternatives, supporting the effectiveness of the training-calibrated rule.

**Table 4. BankMini explored validation (1,003 queries).** Fixed is reused; adaptive conditions are new paired fits. Online shares pool actual optimized forwards.

| Condition       | Validation Acc@1 (%) | Online pooled hard share |
|-----------------|----------------------|--------------------------|
| fixed           | 93.12 ± 0.24         | 28.68%                   |
| adaptive30      | 92.44 ± 0.36         | 30.00%                   |
| adaptive50      | 92.02 ± 0.28         | 50.00%                   |
| dynamic uniform | 92.28 ± 0.21         | 65.97%                   |

Adaptive30−Fixed is **−0.678 points**, CI \[−1.256, −0.100\], adjusted $`p=0.081892`$; Adaptive50−Fixed is **−1.097 points**, CI \[−1.675, −0.538\], adjusted $`p=0.001600`$. Their comparisons with Dynamic Uniform are +0.160/−0.259 points, both adjusted $`p=0.732927`$. The comparison favors Fixed among these four tested strategies. Adaptive targets were achieved accurately, with maximum error below $`7.5\times10^{-7}`$.

<figure>
<embed src="../figures/fig06_adaptive.pdf" style="width:100.0%" />
<figcaption aria-hidden="true">Fixed calibration and adaptive strategies on explored validation. Left: five paired seeds and mean bars. Right: actual pooled hard-source allocation during training.</figcaption>
</figure>

Fixed’s 28.68% online share is close to Adaptive30’s target, yet their retrieval means differ. This highlights per-tuple allocation, negative strength and representation dynamics beyond the average hard-source fraction.

# Discussion and future work

## Insights from the combined evidence

Our method and experiments show that **sampling informative negatives and allocating their influence are separate design decisions**. Equal hard/random counts produce strongly unequal objective allocation. Training-only calibration turns this observation into a practical fixed source rule, with significant gains over matched Uniform in all four settings.

The benefits extend beyond this matched control. Fixed exceeds Original Random’s Acc@1 mean in three settings, attains the highest Banking77/MPNet mean, and improves all twelve secondary means over Vanilla. These descriptive patterns demonstrate broad retrieval value alongside the strongest primary effect on BankMini.

Ablations explain the local–global behavior: Fixed combines Random-only’s strong global accuracy with 31.0% lower hard-panel loss, and exceeds Hard-only’s accuracy by 1.529 points. The four-strategy validation comparison further supports fixed calibration as an effective simple choice. The combined contribution is a lightweight method, controlled evaluation and evidence for complementary local and global supervision.

## Limitations

The benchmarks were reused during the project and validation was explored; follow-up evidence is not an untouched final confirmation. We use five seeds, and query CIs condition on the fitted model pairs. Cross-setting differences are descriptive, without a formal interaction test. Pretraining, tokenization, optimization and dataset properties can jointly affect outcomes. Budgets are matched within settings and differ across datasets.

Uniform and source-removal mass matching hold at initialization rather than throughout training. Source-removal endpoints combine two active negatives with retained-source rescaling. Historical BankMini Lexical uses a different Torch-seed policy; historical and later controls are reported separately. Follow-ups use Python 3.12.16 versus historical 3.12.14, with the same 48 dependencies and relevant flags.

Secondary-metric gains and Random comparisons are descriptive; nonsignificant differences do not establish equivalence. Common panels are constructed diagnostics. Probability allocation and geometry do not identify parameter-gradient balance or a unique causal mediator. The 81-pair semantic worksheet remains uncompleted, so false-negative contamination has not been established. Adaptive findings concern the four tested strategies on explored BankMini validation.

## Future work

**Dual-objective decoupled learning.** Source complementarity motivates separate objectives or representation branches for local hard-negative discrimination and global retrieval. A future study could compare this decoupling with Fixed SBCL under matched budgets, selecting objective weights on fresh validation data.

**Query-dependent Source Routing.** Following the presentation, a lightweight function could predict $`\alpha(q)`$ per training anchor and assign relative hard/random source weights proportional to $`\alpha(q)`$ and $`1-\alpha(q)`$. Difficulty and similarity margins could guide allocation; comparisons with fixed weights would measure retrieval quality, local discrimination and training cost.

Both directions are proposed future work. Completing blinded annotation and expanding domains, seeds and fresh evaluation populations would test how broadly the observed source complementarity applies.

# Conclusion

We proposed Fixed SBCL, a training-calibrated source-reweighting method for fine-grained intent retrieval. It significantly improves over matched Uniform across four settings, exceeds Original Random’s Acc@1 mean in three, and attains the highest evaluated mean on Banking77/MPNet. All twelve secondary retrieval means improve over Vanilla. Ablations reveal complementary supervision through a 31.0% hard-loss reduction relative to Random-only and a 1.529-point accuracy gain over Hard-only. Fixed calibration also achieves the highest validation mean among four tested strategies. The results make source allocation a practical way to coordinate local discrimination and global retrieval, motivating decoupled objectives and training-query-dependent source routing.

# Team contributions and implementation assistance

All five members attended the offline presentation.

| Member | Contribution |
|----|----|
| Pan Yuxuan | Led project coordination, follow-up experimental design and result analysis, research-narrative integration and final-report drafting; principal presentation speaker and question-answering lead. |
| Sun Chenrui | Prepared presentation slides and visual materials; supported project quality assurance and presentation checks. |
| Li Jiaying | Implemented and conducted the initial experiments, including the initial training and evaluation workflow. |
| Tang Zekun | Organized related literature and checked method descriptions and experimental protocols. |
| Zhang Ziwei | Checked result tables and figures; supported report proofreading and final document quality checks. |

**AI assistance.** Codex was used mainly for coding, writing assistance and project build support. The research ideas were developed by the team.

**Artifacts.** Code, configurations, numerical data and figures accompany the report.[^1]

# References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-R08" class="csl-entry">

Casanueva, Iñigo, Tadas Temčinas, Daniela Gerz, Matthew Henderson, and Ivan Vulić. 2020. “Efficient Intent Detection with Dual Sentence Encoders.” *2nd Workshop on Natural Language Processing for Conversational AI*. <https://doi.org/10.18653/v1/2020.nlp4convai-1.5>.

</div>

<div id="ref-R05" class="csl-entry">

Chuang, Ching-Yao, Joshua W. Robinson, Yen-Chen Lin, Antonio Torralba, and Stefanie Jegelka. 2020. “Debiased Contrastive Learning.” *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. <https://proceedings.neurips.cc/paper/2020/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html>.

</div>

<div id="ref-R02" class="csl-entry">

Gao, Tianyu, Xingcheng Yao, and Danqi Chen. 2021. “SimCSE: Simple Contrastive Learning of Sentence Embeddings.” *EMNLP*. <https://doi.org/10.18653/v1/2021.emnlp-main.552>.

</div>

<div id="ref-R03" class="csl-entry">

Karpukhin, Vladimir, Barlas Oguz, Sewon Min, et al. 2020. “Dense Passage Retrieval for Open-Domain Question Answering.” *EMNLP*. <https://doi.org/10.18653/v1/2020.emnlp-main.550>.

</div>

<div id="ref-SW" class="csl-entry">

Kassis, Timothy, Vinayak Agarwal, Yuhuan He, Darshil Patel, and Aubrey M. Brueckner. 2026. “Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents.” In *arXiv*. Preprint. <https://doi.org/10.48550/arXiv.2609.00065>.

</div>

<div id="ref-R09" class="csl-entry">

Larson, Stefan, Anish Mahendran, Joseph J. Peper, et al. 2019. “An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction.” *EMNLP-IJCNLP*. <https://doi.org/10.18653/v1/D19-1131>.

</div>

<div id="ref-R01" class="csl-entry">

Reimers, Nils, and Iryna Gurevych. 2019. “Sentence-BERT: Sentence Embeddings Using Siamese BERT-Networks.” *EMNLP-IJCNLP*. <https://doi.org/10.18653/v1/D19-1410>.

</div>

<div id="ref-R04" class="csl-entry">

Robinson, Joshua, Ching-Yao Chuang, Suvrit Sra, and Stefanie Jegelka. 2021. “Contrastive Learning with Hard Negative Samples.” *ICLR*. <https://arxiv.org/abs/2010.04592>.

</div>

<div id="ref-MPNET" class="csl-entry">

Song, Kaitao, Xu Tan, Tao Qin, Jianfeng Lu, and Tie-Yan Liu. 2020. “MPNet: Masked and Permuted Pre-Training for Language Understanding.” *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. <https://proceedings.neurips.cc/paper/2020/hash/c3a690be93aa602ee2dc0ccab5b7b67e-Abstract.html>.

</div>

<div id="ref-R07" class="csl-entry">

Wang, Feng, and Huaping Liu. 2021. “Understanding the Behaviour of Contrastive Loss.” *CVPR*. <https://arxiv.org/abs/2012.09740>.

</div>

<div id="ref-MINILM" class="csl-entry">

Wang, Wenhui, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou. 2020. “MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.” *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. <https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html>.

</div>

<div id="ref-R06" class="csl-entry">

Wang, Xun, Xintong Han, Weilin Huang, Dengke Dong, and Matthew R. Scott. 2019. “Multi-Similarity Loss with General Pair Weighting for Deep Metric Learning.” *CVPR*. <https://arxiv.org/abs/1904.06627>.

</div>

</div>

# Detailed primary-test metrics

Primary Banking77/CLINC queries number 3,073/4,498. Entries are mean ± sample SD across five fits; Frozen is one pretrained encoder without seed SD. Historical BankMini Frozen/Lexical remain in Appendix B with the original full test with their cohort labels.

### Banking77 + MiniLM

| Condition         | Acc@1 (%)    | Acc@3 (%)    | Acc@5 (%)    | MRR@10          |
|-------------------|--------------|--------------|--------------|-----------------|
| Original Random   | 92.47 ± 0.13 | 95.98 ± 0.16 | 96.93 ± 0.11 | 0.9440 ± 0.0008 |
| Restricted Random | 92.35 ± 0.24 | 95.87 ± 0.18 | 96.92 ± 0.33 | 0.9434 ± 0.0020 |
| Vanilla Mixed     | 91.36 ± 0.23 | 95.09 ± 0.13 | 96.07 ± 0.20 | 0.9341 ± 0.0016 |
| Uniform           | 91.24 ± 0.30 | 95.31 ± 0.17 | 96.39 ± 0.12 | 0.9348 ± 0.0017 |
| Fixed SBCL        | 92.27 ± 0.29 | 95.74 ± 0.07 | 96.78 ± 0.18 | 0.9422 ± 0.0019 |
| Mixed Random-only | 92.31 ± 0.26 | 95.68 ± 0.15 | 96.67 ± 0.17 | 0.9420 ± 0.0021 |
| Mixed Hard-only   | 90.75 ± 0.26 | 94.94 ± 0.17 | 96.04 ± 0.19 | 0.9308 ± 0.0015 |

### CLINC150 + MiniLM

| Condition       | Acc@1 (%)    | Acc@3 (%)    | Acc@5 (%)    | MRR@10          |
|-----------------|--------------|--------------|--------------|-----------------|
| Frozen          | 88.06        | 94.20        | 96.09        | 0.9145          |
| Original Random | 95.05 ± 0.30 | 97.44 ± 0.19 | 98.02 ± 0.16 | 0.9635 ± 0.0021 |
| Lexical Hard    | 95.59 ± 0.19 | 97.07 ± 0.08 | 97.42 ± 0.05 | 0.9640 ± 0.0012 |
| Vanilla Mixed   | 95.66 ± 0.19 | 97.20 ± 0.17 | 97.60 ± 0.18 | 0.9652 ± 0.0017 |
| Uniform         | 95.03 ± 0.20 | 97.33 ± 0.20 | 97.85 ± 0.11 | 0.9629 ± 0.0013 |
| Fixed SBCL      | 95.62 ± 0.21 | 97.46 ± 0.05 | 98.01 ± 0.09 | 0.9666 ± 0.0013 |

### Banking77 + MPNet

| Condition       | Acc@1 (%)    | Acc@3 (%)    | Acc@5 (%)    | MRR@10          |
|-----------------|--------------|--------------|--------------|-----------------|
| Frozen          | 92.58        | 96.39        | 97.40        | 0.9469          |
| Original Random | 92.82 ± 0.07 | 96.24 ± 0.10 | 97.15 ± 0.23 | 0.9472 ± 0.0011 |
| Lexical Hard    | 92.53 ± 0.29 | 95.39 ± 0.29 | 96.07 ± 0.35 | 0.9413 ± 0.0025 |
| Vanilla Mixed   | 92.72 ± 0.21 | 95.43 ± 0.16 | 96.26 ± 0.06 | 0.9427 ± 0.0010 |
| Uniform         | 92.28 ± 0.13 | 95.58 ± 0.23 | 96.48 ± 0.22 | 0.9413 ± 0.0013 |
| Fixed SBCL      | 92.94 ± 0.13 | 96.04 ± 0.23 | 96.84 ± 0.16 | 0.9466 ± 0.0011 |

### CLINC150 + MPNet

| Condition       | Acc@1 (%)    | Acc@3 (%)    | Acc@5 (%)    | MRR@10          |
|-----------------|--------------|--------------|--------------|-----------------|
| Frozen          | 91.15        | 96.06        | 97.51        | 0.9385          |
| Original Random | 96.50 ± 0.17 | 98.11 ± 0.05 | 98.42 ± 0.07 | 0.9737 ± 0.0010 |
| Lexical Hard    | 97.28 ± 0.14 | 97.93 ± 0.13 | 98.10 ± 0.09 | 0.9764 ± 0.0012 |
| Vanilla Mixed   | 97.14 ± 0.17 | 97.93 ± 0.12 | 98.15 ± 0.06 | 0.9757 ± 0.0015 |
| Uniform         | 96.61 ± 0.27 | 97.95 ± 0.10 | 98.25 ± 0.05 | 0.9735 ± 0.0016 |
| Fixed SBCL      | 96.90 ± 0.17 | 98.15 ± 0.11 | 98.40 ± 0.13 | 0.9759 ± 0.0012 |

# Validation, full-test populations and historical controls

Validation is explored development evidence: Banking77 uses 1,003 queries and CLINC primary uses 2,997. Complete tests use 3,080/4,500 queries, separate from primary results.

| Setting          | Condition       | Validation Acc@1 (%) | Full-test Acc@1 (%) |
|------------------|-----------------|----------------------|---------------------|
| Banking / MiniLM | Original Random | 93.22 ± 0.10         | 92.49 ± 0.13        |
| Banking / MiniLM | Vanilla Mixed   | 91.86 ± 0.60         | 91.38 ± 0.23        |
| Banking / MiniLM | Uniform         | 91.57 ± 0.29         | 91.26 ± 0.30        |
| Banking / MiniLM | Fixed SBCL      | 93.12 ± 0.24         | 92.29 ± 0.29        |
| CLINC / MiniLM   | Original Random | 95.52 ± 0.38         | 95.00 ± 0.30        |
| CLINC / MiniLM   | Lexical Hard    | 96.32 ± 0.31         | 95.55 ± 0.19        |
| CLINC / MiniLM   | Vanilla Mixed   | 96.45 ± 0.26         | 95.62 ± 0.19        |
| CLINC / MiniLM   | Uniform         | 95.54 ± 0.16         | 94.99 ± 0.20        |
| CLINC / MiniLM   | Fixed SBCL      | 95.94 ± 0.13         | 95.58 ± 0.21        |
| Banking / MPNet  | Original Random | 93.70 ± 0.33         | 92.84 ± 0.07        |
| Banking / MPNet  | Lexical Hard    | 93.90 ± 0.43         | 92.55 ± 0.29        |
| Banking / MPNet  | Vanilla Mixed   | 93.58 ± 0.53         | 92.74 ± 0.21        |
| Banking / MPNet  | Uniform         | 93.38 ± 0.52         | 92.30 ± 0.13        |
| Banking / MPNet  | Fixed SBCL      | 93.92 ± 0.20         | 92.95 ± 0.13        |
| CLINC / MPNet    | Original Random | 97.04 ± 0.19         | 96.46 ± 0.17        |
| CLINC / MPNet    | Lexical Hard    | 97.59 ± 0.15         | 97.24 ± 0.14        |
| CLINC / MPNet    | Vanilla Mixed   | 97.61 ± 0.14         | 97.09 ± 0.17        |
| CLINC / MPNet    | Uniform         | 97.15 ± 0.12         | 96.56 ± 0.27        |
| CLINC / MPNet    | Fixed SBCL      | 97.39 ± 0.28         | 96.86 ± 0.17        |

## Historical Banking77/MiniLM cohort

These historical results use all 3,080 queries and retain the original sampler cohorts.

| Historical cohort  | Acc@1 (%)    | Acc@3 (%)    | Acc@5 (%)    | MRR@10          |
|--------------------|--------------|--------------|--------------|-----------------|
| TF-IDF             | 72.89        | 87.18        | 91.53        | 0.8080          |
| Frozen MiniLM      | 91.92        | 95.78        | 96.82        | 0.9404          |
| Historical Random  | 92.43 ± 0.23 | 95.86 ± 0.15 | 97.05 ± 0.22 | 0.9438 ± 0.0011 |
| Historical Lexical | 91.25 ± 0.10 | 94.79 ± 0.16 | 95.75 ± 0.26 | 0.9322 ± 0.0012 |
| Historical Mixed   | 91.13 ± 0.22 | 95.11 ± 0.18 | 96.11 ± 0.16 | 0.9330 ± 0.0015 |
| RRF k=60           | 90.42        | 95.71        | 97.01        | 0.9329          |

Historical Lexical−Random effects are −1.182 pp on the full test (CI \[−1.688, −0.682\]) and −1.185 pp after overlap exclusion (CI \[−1.692, −0.690\]); both raw p-values are 0.00010. RRF k=60 is the evaluated fusion baseline.

## Hard-dose controls on explored validation

Dose controls use zero, one, two or four hard negatives with restricted random backfill. Shared-Torch and historical-seed-policy hard100 are reported separately. The registered dose contrasts did not pass Holm (C1 adjusted p=0.06749).

| Condition         | Validation Acc@1 (%) | Hard loss | Index margin |
|-------------------|----------------------|-----------|--------------|
| original random   | 93.22 ± 0.10         | 1.038     | 0.1382       |
| restricted random | 93.28 ± 0.25         | 1.081     | 0.1404       |
| hard25            | 92.46 ± 0.26         | 0.518     | 0.0854       |
| hard50            | 91.86 ± 0.60         | 0.462     | 0.0839       |
| hard100 shared    | 92.08 ± 0.36         | 0.418     | 0.0775       |
| hard100 legacy    | 91.68 ± 0.81         | 0.415     | 0.0778       |

<figure>
<embed src="../figures/fig07_sampling_dose.pdf" style="width:100.0%" />
<figcaption aria-hidden="true">Sampler and dose diagnostics. A: frozen cosine hardness by seed; B: effective negative intents by anchor intent, macro-averaged within seed; C: dose means and sample SD across five seeds. Hardness and diversity co-vary across samplers.</figcaption>
</figure>

The proposed diversity intervention increased label diversity for 49.97% of baseline tuples and fell back for 50.03%. However, the changed-only semantic mean shift (−0.005266) and Wasserstein distance (0.005295) exceeded the prespecified 0.005 tolerances. No diversity training was run.

# Paired inference and seed-level effects

**Table C1. Paired Acc@1 effects.** CIs are unadjusted, query-conditional 95% bootstrap intervals. P-values retain original Holm families except the explicitly raw historical secondary contrast. Correction families are reported separately.

| Setting | Contrast | Effect (pp) | 95% CI | Adjusted p |
|----|----|----|----|----|
| Banking / MiniLM | Lexical − Random | -1.185 | \[-1.692, -0.690\] | 0.000100 raw |
| Banking / MiniLM | Fixed − Vanilla | +0.911 | \[+0.501, +1.321\] | 0.000200 |
| Banking / MiniLM | Fixed − Uniform | +1.035 | \[+0.638, +1.432\] | 0.000200 |
| CLINC / MiniLM | Lexical − Random | +0.542 | \[+0.169, +0.912\] | 0.008799 |
| CLINC / MiniLM | Fixed − Vanilla | -0.036 | \[-0.338, +0.267\] | 0.844416 |
| CLINC / MiniLM | Fixed − Uniform | +0.591 | \[+0.298, +0.885\] | 0.000600 |
| Banking / MPNet | Lexical − Random | -0.286 | \[-0.735, +0.156\] | 0.428557 |
| Banking / MPNet | Fixed − Vanilla | +0.215 | \[-0.137, +0.573\] | 0.428557 |
| Banking / MPNet | Fixed − Uniform | +0.657 | \[+0.325, +0.983\] | 0.000600 |
| CLINC / MPNet | Lexical − Random | +0.778 | \[+0.489, +1.085\] | 0.000300 |
| CLINC / MPNet | Fixed − Vanilla | -0.236 | \[-0.485, +0.004\] | 0.065593 |
| CLINC / MPNet | Fixed − Uniform | +0.293 | \[+0.076, +0.511\] | 0.020398 |

The separate source-removal family gives Fixed−Random-only −0.033 pp, CI \[−0.312, 0.260\], raw/adjusted p=0.859614; Fixed−Hard-only +1.529 pp, CI \[1.015, 2.044\], raw p=0.000100 and Holm2 p=0.000200.

**Table C2. All five paired seed differences (pp).** Columns preserve seed order. Seed differences and query CIs summarize different sources of variability.

| Setting          | Contrast         | 13     | 29     | 43     | 71     | 101    |
|------------------|------------------|--------|--------|--------|--------|--------|
| Banking / MiniLM | Lexical − Random | -1.497 | -1.204 | -0.683 | -1.399 | -1.139 |
| Banking / MiniLM | Fixed − Vanilla  | +1.009 | +0.586 | +1.139 | +1.302 | +0.521 |
| Banking / MiniLM | Fixed − Uniform  | +0.911 | +0.976 | +1.334 | +0.781 | +1.171 |
| CLINC / MiniLM   | Lexical − Random | +0.111 | +1.000 | +0.689 | +0.111 | +0.800 |
| CLINC / MiniLM   | Fixed − Vanilla  | -0.333 | +0.044 | +0.356 | -0.333 | +0.089 |
| CLINC / MiniLM   | Fixed − Uniform  | +0.511 | +0.489 | +0.645 | +0.667 | +0.645 |
| Banking / MPNet  | Lexical − Random | -0.358 | -0.163 | -0.488 | -0.651 | +0.228 |
| Banking / MPNet  | Fixed − Vanilla  | -0.098 | +0.488 | -0.130 | +0.488 | +0.325 |
| Banking / MPNet  | Fixed − Uniform  | +0.553 | +0.814 | +0.618 | +0.683 | +0.618 |
| CLINC / MPNet    | Lexical − Random | +0.956 | +1.112 | +0.556 | +0.645 | +0.622 |
| CLINC / MPNet    | Fixed − Vanilla  | -0.089 | -0.400 | -0.022 | -0.534 | -0.133 |
| CLINC / MPNet    | Fixed − Uniform  | +0.311 | -0.044 | +0.245 | +0.133 | +0.823 |
| Banking / MiniLM | Fixed − R-only   | -0.065 | -0.163 | +0.390 | -0.325 | +0.000 |
| Banking / MiniLM | Fixed − H-only   | +1.334 | +1.497 | +1.790 | +1.595 | +1.432 |

Adaptive inference is validation-only. Its four-comparison Holm family includes A30/A50 versus Fixed and versus Dynamic Uniform. Complete raw statistics remain in the source JSON.

# Reproducibility and provenance

## Model and environment identity

MiniLM: sentence-transformers/all-MiniLM-L6-v2, revision:

`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`

MPNet: sentence-transformers/all-mpnet-base-v2, revision:

`e8c3b32edf5434bc2275fc9bab85f82640a19130`

MPNet safetensors SHA256:

`78c0197b6159d92658e319bc1d72e4c73a9a03dd03815e70e555c5ef05615658`

The MPNet model card declares Apache-2.0. Its tokenizer, configuration and weight identities are preserved in the packaged model provenance. Both backbones use mask-aware mean pooling and L2 normalization.

The independent environment excludes system site-packages. Key versions: PyTorch 2.11.0+cu128, Transformers 4.57.6, Sentence-Transformers 5.2.0, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, Matplotlib 3.10.9. The RTX 5060 Laptop GPU uses native CUDA/BF16. New follow-ups record Python 3.12.16 versus historical 3.12.14; all 48 locked dependencies match.

## Training budget

| Execution group | Full fits | Updates/fit | Configured updates |
|----|----|----|----|
| Historical sampling cohort | 15 | 1,126 | 16,890 |
| Hard-dose/Torch-policy follow-ups | 30 | 1,126 | 33,780 |
| BankMini Fixed/Uniform/Vanilla | 15 | 1,126 | 16,890 |
| CLINC150 MiniLM | 25 | 1,876 | 46,900 |
| Adaptive Banking77 validation | 15 | 1,126 | 16,890 |
| Banking77 MPNet | 25 | 1,126 | 28,150 |
| Source-removal follow-up | 10 | 1,126 | 11,260 |
| CLINC150 MPNet follow-up | 25 | 1,876 | 46,900 |
| **Total** | **160** | Within-setting budgets | **217,660** |

The budget includes repeated control fits. In BankMini, the Vanilla weighting control reproduces the two-hard-dose control’s training and validation outputs.

## Reproduction materials

The reproduction package contains the paper source and figures, original numerical tables, paired-test outputs, training configurations and implementation snapshots. Paths are relative to the package root.

| Material | Package path |
|----|----|
| Paper source and figures | `report/` |
| Complete numerical results | `data/all_results_1191_rows.csv` |
| Paired effects and statistics | `data/paired_effects.csv`; `data/statistics/` |
| Full-precision calibration | `data/calibration_full_precision.json` |
| Figure source data index | `data/figure_data_index.json` |
| Training configurations | `protocols/training_configurations.json` |
| Model provenance | `protocols/model_provenance.json` |
| Protocol and data sources | `protocols/EXPERIMENTAL_PROTOCOL.md` |
| Implementation snapshots | `code/` |
| Environment lock | `code/Experiment_Workspace/requirements-lock.txt` |

Model revisions and asset hashes are recorded in the provenance file. The supplied source and figures support paper compilation, and the numerical tables support inspection of all reported results. Training reproduction uses the listed datasets and original project layout. Large checkpoints, embeddings and full rankings remain in the complete project archive.

[^1]: Report preparation also used Scientific Agent Skills ([Kassis et al. 2026](#ref-SW)).
