# Implementation provenance

The release preserves the historical module relationships under reproduction/. Portable code in src/sbcl selects existing function/class definitions using the same AST reuse pattern already used by the original CLINC and MPNet adapters. It binds dataset, model, tuple and output paths without importing workspace-wide orchestration hooks.

- Fixed/Uniform/Vanilla loss: reproduction/Experiment_Workspace/phase5/losses.py.
- Source-removal zero-weight loss: reproduction/Phase7_SourceAblation/src/experiment.py.
- Adaptive rules, detached per-tuple log weights: reproduction/Phase6B_Adaptive/src/adaptive.py.
- Calibration: reproduction/Experiment_Workspace/phase5/calibration.py.
- Training/update/resume: phase5/training.py and experiment/train.py, integrity.py.
- CLINC budget adaptation and pure-source diagnostics: reproduction/Phase6A_CLINC150/src/adapter.py.
- Sampling: experiment/train.py, pilot/lexical.py and phase4/samplers.py.
- Core ranking/metrics: experiment/common.py and retrieval_metrics.py.

Only release copies of machine-specific storage/PPT paths are changed to relative paths. Original files, recorded configurations, losses and statistical outputs remain intact in the internal archive. Original source fingerprints are historical evidence, not hashes of the relocated release. release-manifest.json identifies current distributed files, and docs/source_provenance.json links original and released source hashes.

The portable entry records new release-bound paths in new execution manifests. It does not claim an unchanged historical run fingerprint after relocation. Reproduction/ phase-level orchestrators retain their original registry/cache dependencies; their commands require the corresponding original layout. The portable entry supports the principal fixed, adaptive and source-removal methods; dose/legacy orchestration remains in the preserved modules.
