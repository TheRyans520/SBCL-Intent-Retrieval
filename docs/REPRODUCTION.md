# Reproduction

## Environment

Use an independent Python 3.12 virtual environment, without system site packages. Install the locked CUDA build before the remaining dependencies:

    python -m venv .venv
    .venv/Scripts/python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
    .venv/Scripts/python -m pip install -r requirements-lock.txt

On Linux use .venv/bin/python in place of .venv/Scripts/python. The lock records the original Windows GPU environment; a different platform may need a separate installation resolution, which must be documented. Recorded software includes BF16 training, FP32 evaluation, and TF32 disabled. The completed experiment environments remain the reference; a fresh clone has not undergone another full training run.

## External resources

Obtain datasets from the original sources listed in THIRD_PARTY_NOTICES.md. Banking CSV columns are text,category in their official row order (10,003 training and 3,080 test). CLINC uses the official data_full.json in-scope train/val/test, converted by the original ingest function in reproduction/Phase6A_CLINC150/src/prepare.py to CSV text,category (15,000/3,000/4,500). Original row order and CSV serialization matter: the runner rejects a mismatched train SHA.

Pinned models are listed in protocols/model_provenance.json. Download their exact revisions from Hugging Face, including configuration, tokenizer, vocabulary and model.safetensors. The training entry validates every recorded model asset SHA before loading. Acquired assets belong in ignored local directories such as datasets/ and artifacts/.

## Recorded configurations and exact tuples

protocols/training_configurations.json describes all 160 completed fits, including repeated controls. configs/tuple_index.json maps 145 later fits to 40 byte-identical, deduplicated tuple files. The 15 historical fits predate explicit tuple files; their sampling functions and recorded configurations remain available in reproduction/Experiment_Workspace/experiment/. They are not silently substituted with later control cohorts.

List the recorded run keys:

    python scripts/train.py --list

Pick one complete key from this output. Inspect its original inputs before training:

    python scripts/prepare.py --run-key KEY_FROM_LIST --train-csv datasets/banking/train.csv

KEY_FROM_LIST is a CLI argument selected from the actual list, not a remote URL. The checker validates original tuple SHA/content, shape, labels and normalized-text exclusions. No model is loaded.

## Training

    python scripts/train.py --run-key KEY_FROM_LIST --train-csv datasets/banking/train.csv --model-dir artifacts/minilm --output outputs/reproduction --allow-training

For a CLINC key use its official train CSV and corresponding pinned model directory. The portable entry covers Random, Lexical, Vanilla, Uniform, Fixed SBCL, source-removal endpoints and the three tested adaptive rules. It loads the original function definitions without executing historical workspace guards or orchestration. The existing CLINC budget transform adapts 9,000/563/1,126 to 15,000/938/1,876. Core loss, microbatching, AdamW defaults, RNG seeding, checkpoint/RNG resume and final-epoch logic are retained. Tuple locations are rebound and a new run manifest records the original configuration fingerprint and current code/environment; historical manifests are never relabeled as new executions.

Hard-dose and legacy-policy scripts remain in reproduction/Experiment_Workspace/phase4/. Those original orchestration commands require restoration of their original cache/registry layout; they are not interchangeable with the portable fixed-weight entry. Use the supplied recorded dose results for paper inspection. No end-to-end rerun of all 160 fits is claimed for this reorganized release.

The runner requires CUDA BF16 and the original fixed budget; it has no tuning flags. Separate run keys produce separate output directories. Do not reuse outputs after code/environment changes. A different path binding generates a new run configuration and cannot resume an old local-workspace checkpoint invisibly.

## Evaluation

    python scripts/evaluate.py --dataset Banking77 --split test --train-csv datasets/banking/train.csv --query-csv datasets/banking/test.csv --model-dir artifacts/minilm --checkpoint outputs/reproduction/runs/RUN_ID/final.pt --output outputs/evaluation --allow-inference

Omit --checkpoint for a frozen encoder. For Banking validation, --query-csv accepts the original train CSV and the fixed validation rows are selected internally. CLINC uses the separate val/test CSV. The script reuses attention-mask mean/L2, max length 64, FP32 encoding, full-index GPU cosine, original round12 stable ties, and the original metrics function. It reports full and duplicate-excluded populations separately. Exact local-panel and source-allocation diagnostic implementations remain in reproduction/ and their existing numerical results are in data/.

## Statistics and figures

The release retains original paired outputs under data/statistics/ and data/paired_effects.csv. The original query-paired procedures are in reproduction/Experiment_Workspace/phase6/inference6.py and experiment/stats.py: 10,000 draws each, five model pairs retained together per query, original interleaving and Holm families. These published results were not recomputed during packaging. Secondary metric mean differences are descriptive.

Seven existing figures are supplied as PNG and PDF in figures/. data/figure_data_index.json maps them to original data. The complete unified results table is data/all_results_1191_rows.csv; supplementary per-model/per-seed rows and compact query outcomes are preserved separately. Historical source hashes refer to original artifacts; release-manifest.json records the files in this distribution.

## Validation scope

Paper: independently compiled from the unpacked source-only ZIP and all pages rendered. Code release: syntax, imports, function provenance, tuple identities, CLI entry points, README links and synthetic loss/calibration interfaces checked without encoder inference or optimization. Full model training/evaluation in the rearranged repository has not been executed again. The original 160 completed fits and their outcomes remain frozen.
