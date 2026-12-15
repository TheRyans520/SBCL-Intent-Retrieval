# Experimental protocol and data sources

Task: same-intent retrieval using cosine-ranked sentence embeddings against a fixed training index. Banking77 has77intents,9000index documents,1003validation queries and3080official test queries;3073overlap-excluded queries form the primary test. CLINC150 uses150in-scope intents,15000train/index,3000validation and4500test;primary validation/test sizes are2997/4498. Official labels are retained.

Data papers: Casanueva etal.(2020), Efficient Intent Detection with Dual Sentence Encoders, https://aclanthology.org/2020.nlp4convai-1.5/ ; Larson etal.(2019), An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction, https://aclanthology.org/D19-1131/ . Obtain the original benchmark corpora from their released data sources. The supplied split/population metadata defines overlap exclusions and original query IDs.

Each tuple has one same-intent positive and four distinct different-intent negatives. TF-IDF is fitted only on the index; lexical negatives come from the fixed eligible top20. Mixed uses2hard+2random, excluding the whole shortlist from the random half. Fixed/Uniform/Vanilla share exact tuples, input order and Torch initialization within a setting. Source-removal arms keep four forward slots with two active negatives and recalibrated retained-source weights.

Training: seeds13/29/43/71/101; two epochs; AdamW2e-5,betas.9/.999,epsilon1e-8,weight_decay.01;temperature.05,max_length64;microbatch4/effective16;BF16training/FP32evaluation;Banking1126updates,CLINC1876updates. Embeddings use attention-mask mean pooling and L2normalization,384D MiniLM or768D MPNet. Pinned models and file identities are in model_provenance.json. Full-precision weights and calibration diagnostics are in data/calibration_full_precision.json.

Calibration pools90000Banking/150000CLINC frozen training tuples. Fixed solves pooled hard probability share.5 with wh+wr2. Uniform matches Fixed's initial mean total negative probability. Exact source-removal weights and all recorded configurations are supplied in training_configurations.json. Historical configurations are provided to the extent retained in metadata; the paper records cohort/seed-policy differences.

Primary outcomes: Acc1/3/5 andMRR10. Diagnostics: common unweighted hard/random panel loss and margin, full-index margin, sampler hardness/diversity and optimized-forward source allocation. Adaptive rules were evaluated on explored Banking validation only.

Inference procedure: original paired-query randomization and bootstrap10000draws each; five fitted pairs stay together per query. Seed7607, batches of1000sign then1000bootstrap draws repeated10times. Original unadjusted query-bootstrap95%CIs and Holm families are retained in data/statistics. Compact existing query outcomes are in data/query_metrics; complete/overlap-excluded populations remain distinct. BankMini historical Lexical–Random uses its original cohort.
