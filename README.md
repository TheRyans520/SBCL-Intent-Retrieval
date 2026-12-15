# SBCL Intent Retrieval

**Calibrated source reweighting for contrastive intent retrieval.**

[Research repository](https://github.com/TheRyans520/SBCL-Intent-Retrieval) · [Licensing](LICENSING.md) · [Reproduction](docs/REPRODUCTION.md)

## 1. Project Overview

This project studies how the composition and probability allocation of explicit negatives shape sentence-embedding retrieval. We propose **Fixed Source-Balanced Contrastive Learning (Fixed SBCL)**, which calibrates separate hard and random source weights using frozen training embeddings, then keeps these weights fixed during fine-tuning.

The study comprises **160 complete training executions, including repeated controls**, across Banking77 and CLINC150 with MiniLM and MPNet, plus controlled hard-negative dose, source-removal and adaptive-weighting analyses. The report and results preserve each experiment's population and comparison family.

![Paired Fixed SBCL effects across four settings](figures/fig04_effects.png)

## 2. Research Motivation

Hard negatives strengthen local discrimination, but their contribution to the contrastive denominator can greatly exceed their numerical share. With two hard and two random negatives, hard sources received about 85–92% of online negative probability in Vanilla Mixed across the evaluated settings. This motivates measuring and calibrating source allocation alongside retrieval accuracy, without assuming one negative composition is best in every setting.

## 3. Fixed SBCL Method

For positive logit z+ and two negatives from each source, the per-anchor objective is:

    L = log(exp(z+) + wh * sum_h exp(zh) + wr * sum_r exp(zr)) - z+

The positive weight is one. Training-only calibration solves a pooled hard-source probability fraction of 0.5 at frozen initialization, subject to wh + wr = 2. We then freeze full-precision weights across all seeds. Matched Uniform applies a single multiplier to match Fixed's mean total negative probability at initialization; Vanilla uses unit weights. The matching does not impose equal online trajectories.

![Method and calibration flow](figures/fig01_method.png)

The implementation reuses the original explicit-negative losses and attention-mask mean pooling followed by L2 normalization. Adaptive30, Adaptive50 and Dynamic Uniform are retained as the three evaluated validation follow-ups.

## 4. Main Contributions

- A calibrated, source-specific weighting method with exact-tuple and shared-initialization matched controls.
- Four-setting evidence: statistically significant Fixed-over-Uniform Acc@1 effects in all four settings; descriptively higher Fixed-over-Random mean Acc@1 in three.
- Consistent positive Fixed-minus-Vanilla mean differences across all twelve secondary Acc@3, Acc@5 and MRR@10 comparisons. These are descriptive comparisons, not twelve significance claims.
- Complementary source behavior in source-removal ablations, and a measured distinction between negative counts, probability allocation, local discrimination and global retrieval.
- Fixed calibration achieved the highest mean validation accuracy among the four tested fixed/adaptive weighting strategies on explored Banking77/MiniLM validation.

## 5. Experimental Setup

| Setting | Index | Primary test queries | Embedding size | Updates / fit |
| --- | ---: | ---: | ---: | ---: |
| Banking77 + MiniLM | 9,000 | 3,073 | 384 | 1,126 |
| CLINC150 + MiniLM | 15,000 | 4,498 | 384 | 1,876 |
| Banking77 + MPNet | 9,000 | 3,073 | 768 | 1,126 |
| CLINC150 + MPNet | 15,000 | 4,498 | 768 | 1,876 |

Five paired seeds: **13, 29, 43, 71, 101**. Fixed protocol: one positive, four explicit negatives, no in-batch negatives, temperature 0.05, AdamW learning rate 2e-5, two epochs, effective batch 16 / microbatch 4, maximum length 64, BF16 training and FP32 evaluation. Final-epoch evaluation; no encoder-specific tuning. Exact model revisions, weight/tokenizer/configuration hashes and full-precision calibration are supplied in [model provenance](protocols/model_provenance.json) and [calibration](data/calibration_full_precision.json).

BankMini denotes Banking77 + MiniLM; BankMPNet denotes Banking77 + MPNet. Historical cohorts and the legacy Lexical Torch-seed offset remain distinct from later shared-seed comparisons. See the [protocol](protocols/EXPERIMENTAL_PROTOCOL.md).

## 6. Main Results

Primary overlap-excluded test Acc@1, percent, mean ± sample SD over five fitted seeds:

| Setting | Original Random | Vanilla Mixed | Matched Uniform | Fixed SBCL |
| --- | ---: | ---: | ---: | ---: |
| Banking77 + MiniLM | 92.4699 ± 0.1314 | 91.3635 ± 0.2331 | 91.2398 ± 0.3013 | 92.2747 ± 0.2898 |
| CLINC150 + MiniLM | 95.0467 ± 0.2972 | 95.6603 ± 0.1947 | 95.0333 ± 0.2011 | 95.6247 ± 0.2129 |
| Banking77 + MPNet | 92.8213 ± 0.0749 | 92.7237 ± 0.2066 | 92.2812 ± 0.1310 | 92.9385 ± 0.1342 |
| CLINC150 + MPNet | 96.5007 ± 0.1683 | 97.1365 ± 0.1689 | 96.6074 ± 0.2684 | 96.9008 ± 0.1741 |

| Fixed minus Uniform | Effect, pp | Unadjusted query-bootstrap 95% CI, pp | Holm-adjusted p |
| --- | ---: | ---: | ---: |
| Banking77 + MiniLM | +1.0348 | [0.6378, 1.4318] | 0.00019998 |
| CLINC150 + MiniLM | +0.5914 | [0.2979, 0.8848] | 0.00059994 |
| Banking77 + MPNet | +0.6573 | [0.3254, 0.9828] | 0.00059994 |
| CLINC150 + MPNet | +0.2935 | [0.0756, 0.5113] | 0.02039796 |

Fixed exceeds matched Uniform significantly in each setting under the original setting-specific Holm families. Its mean Acc@1 exceeds Original Random in three settings, and is the highest among evaluated systems on Banking77/MPNet. Fixed-over-Vanilla top-1 improvement is significant on Banking77/MiniLM; the other three contrasts are inconclusive or have lower point means. All twelve secondary Fixed-minus-Vanilla mean differences are positive and descriptive.

The paired procedure uses 10,000 randomization draws and 10,000 bootstrap draws, keeping all five model pairs together per query. CIs condition on these fitted pairs; they are not seed-population intervals. Original Holm families are kept separate. Full results, adverse/null outcomes and provenance are in [the unified table](data/all_results_1191_rows.csv), [paired effects](data/paired_effects.csv), [per-seed files](data/per_seed/) and [statistical outputs](data/statistics/).

The benchmarks had been reused, validation had been explored, and only five seeds were fitted per condition. Initialization-only mass matching does not establish equal online optimization or parameter-gradient balance. Similarity is not human evidence of false negatives. These limits are discussed in the [manuscript](paper/manuscript.md).

## 7. Source Ablation

On Banking77/MiniLM, Fixed reduces hard-panel loss by **31.0%** relative to Random-only while their Acc@1 point means are close (92.2747% vs 92.3072%). This is not a statistical-equivalence claim. Against Hard-only, Fixed improves Acc@1 by **1.529 percentage points** (95% CI [1.015, 2.044], Holm-adjusted p = 0.00019998). Together, these endpoints show complementary local and global behavior of the two sources.

![Source complementarity in local and global evaluation](figures/fig03_local_global.png)

Fixed calibration also achieved the highest explored-validation mean Acc@1 among Fixed, Adaptive30, Adaptive50 and Dynamic Uniform (93.1206%, 92.4427%, 92.0239%, 92.2832%). Adaptive rules attained their allocation targets but did not improve the Fixed mean. The A30-minus-Fixed contrast does not pass the original Holm threshold. This comparison concerns these four weighting strategies, not every sampler in the study.

![Fixed and adaptive weighting on explored validation](figures/fig06_adaptive.png)

## 8. Reproduction Instructions

Start with [docs/REPRODUCTION.md](docs/REPRODUCTION.md). It separates independently verified paper compilation, inspection of fixed numerical artifacts, portable code-entry checks and full model training reproduction.

    python scripts/check_release.py
    python scripts/train.py --list

Acquire the original corpora and pinned pretrained assets separately; they are not redistributed. The supplied row-ID tuple inputs preserve existing sampling identity. Training is explicitly opt-in and writes to new outputs. The release packaging ran no training, encoder inference or new statistical draws. All 160 original completed fits remain the scientific reference; a complete new 160-fit run of the reorganized checkout is not claimed.

## 9. Repository Structure

    src/sbcl/           Portable binding to preserved research functions
    scripts/            Prepare/check inputs, train, evaluate, validate release
    reproduction/       Original module relationships and method implementations
    configs/            Release settings and exact-tuple index
    inputs/tuples/      Deduplicated row-ID training inputs
    data/               Unified, per-seed, paired and full-precision evidence
    protocols/          Training design, recorded configurations, model provenance
    figures/            Seven existing paper figures, PNG and PDF
    paper/              Public manuscript text and bibliography, without student IDs
    docs/               Reproduction and implementation provenance

Historical report-generation strings such as pending, draft or review can occur inside preserved implementation snapshots; they describe their original phase and are not current approval claims. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) records external-resource attribution. Team software is [MIT licensed](LICENSE); team paper, figures and numerical research materials use [CC BY 4.0](LICENSE-CC-BY-4.0.md). See [licensing scope](LICENSING.md).

## 10. Citation and Contributors

Use [CITATION.cff](CITATION.cff) for the software and cite the accompanying report: *Beyond Negative Sampling: Calibrated Source Reweighting for Intent Retrieval*, Team 52 (2026). Model and dataset papers are listed in [references.json](paper/references.json).

[Contributor responsibilities](CONTRIBUTORS.md) reflect the team's confirmed work. Pan Yuxuan led project coordination, follow-up design/analysis, integration, report drafting, presentation and Q&A; Sun Chenrui, Li Jiaying, Tang Zekun and Zhang Ziwei contributed the slide/QA, initial implementation, literature/protocol and table/figure/proofreading work described there.

Codex was used mainly for coding, writing assistance and project build support. The research ideas were developed by the team.
