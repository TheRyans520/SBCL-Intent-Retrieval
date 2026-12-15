"""Shared constants and helpers. Reuses pilot/lexical.py for the split and TF-IDF."""
import csv
import os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROPOSAL = ROOT.parent
sys.path.insert(0, str(PROPOSAL / "pilot"))
import lexical as pilot  # noqa: E402

ARTIFACT_PROPOSAL = Path(os.environ.get("B77_ORIGINAL_ROOT", str(PROPOSAL.parent / "Original_Artifacts" / "COMP7607_Experiment_LaTeX"))).resolve()
DATA = ARTIFACT_PROPOSAL / "pilot" / "data"
TRAIN_CSV = DATA / "train.csv"
TEST_CSV = DATA / "test.csv"
MODEL_DIR = ARTIFACT_PROPOSAL / "experiment" / "models" / "all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CACHE = ARTIFACT_PROPOSAL / "experiment" / "cache"
RUNS = ROOT / "runs"

SEEDS = [13, 29, 43, 71, 101]
ARMS = ["random", "lexical", "mixed"]
ARM_CODE = {"random": 0, "lexical": 1, "mixed": 2}
TAU = 0.05
MAXLEN = 64
EPOCHS = 2
EFF_BATCH = 16
MICRO = 4
ACCUM = 4
LR = 2e-5
EXPECTED_SHA = "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["text", "category"], reader.fieldnames
        return list(reader)


def load_train():
    sha = hashlib.sha256(TRAIN_CSV.read_bytes()).hexdigest()
    assert sha == EXPECTED_SHA, f"train.csv sha mismatch: {sha}"
    return load_csv(TRAIN_CSV)


def load_test():
    return load_csv(TEST_CSV)


def get_split(rows):
    return pilot.split_rows(rows)


def rng_anchor(seed):
    import random
    return random.Random(seed)


def rng_positive(seed):
    import random
    return random.Random(seed + 1_000_000)


def rng_negative(seed, arm, epoch):
    import random
    return random.Random(seed + 2_000_000 + ARM_CODE[arm] * 100 + epoch)


def rank_scores(scores, n_docs):
    """Full ranking over n_docs; ties by original row id (stable sort)."""
    rounded = np.round(scores.astype(np.float64), 12)
    return np.argsort(-rounded, axis=-1, kind="stable")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    from integrity import atomic_json
    atomic_json(path, obj)


def encode_texts(model, tokenizer, texts, device, batch_size=256):
    """Attention-mask mean pooling + L2 normalization, fp32, no grad."""
    import torch
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            enc = tokenizer(chunk, padding=True, truncation=True,
                            max_length=MAXLEN, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out.append(pooled.float().cpu())
    return torch.cat(out).numpy()


def load_base_model(device):
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModel.from_pretrained(str(MODEL_DIR), local_files_only=True,
                                     use_safetensors=True).to(device)
    return model, tokenizer
