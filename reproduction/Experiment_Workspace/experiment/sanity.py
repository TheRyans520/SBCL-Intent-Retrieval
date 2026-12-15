"""Sanity checks before the primary runs:
1. Tuple validation for every seed/arm/epoch (positives, pools, draws).
2. TF-IDF pilot reproduction incl. the four exchange-rate cases.
3. Encoder pooling/normalization cross-check vs sentence-transformers.
4. Small-batch overfit (60 updates on one fixed effective batch).
5. 100-update timing after warm-up + peak memory.
"""
import json
import time
from collections import Counter

import numpy as np
import torch

import common as C
import train as T


def check_tuples():
    rows = C.load_train()
    index, _ = C.get_split(rows)
    n_checked = 0
    for seed in C.SEEDS:
        rows_, cache = T.load_cache(seed)
        for arm in C.ARMS:
            for epoch in range(C.EPOCHS):
                tuples, _ = T.build_epoch_tuples(rows_, index, seed, arm, epoch, cache)
                assert len(tuples) == 9000
                assert sorted(t[0] for t in tuples) == index
                n_checked += len(tuples)
        print(f"seed {seed}: tuples OK (3 arms x 2 epochs)")
    # lexical pool ordering spot-check against a fresh TF-IDF scorer
    score = C.pilot.build_scorer(rows, index)
    pools = C.load_json(C.CACHE / "lexical_pool.json")
    cat = [r["category"] for r in rows]
    norm = [C.pilot.normalize(r["text"]) for r in rows]
    for a in index[::180]:
        s = score(rows[a]["text"])
        eligible = [j for j in index if cat[j] != cat[a] and norm[j] != norm[a]]
        expect = sorted(eligible, key=lambda j: (-round(s.get(j, 0.0), 12), j))[:20]
        assert pools[str(a)] == expect, f"pool mismatch at anchor {a}"
    print("lexical pool ordering spot-check OK (50 anchors)")
    return n_checked


def check_pilot_cases():
    rows = C.load_train()
    index, valid = C.get_split(rows)
    order = np.load(C.CACHE / "tfidf_val_order.npy")
    pilot = C.load_json(C.PROPOSAL / "pilot" / "validation.json")
    vpos = {q: k for k, q in enumerate(valid)}
    for case in pilot["exchange_errors"]:
        k = vpos[case["query_id"]]
        assert index[int(order[k, 0])] == case["match_id"], case
    print("pilot exchange-rate cases reproduced:", len(pilot["exchange_errors"]))


def check_encoder(device):
    model, tokenizer = C.load_base_model(device)
    texts = ["How do I change my PIN?", "I want to top up my card.", "Exchange rate is wrong"]
    ours = C.encode_texts(model, tokenizer, texts, device)
    norms = np.linalg.norm(ours, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), norms
    from sentence_transformers import SentenceTransformer
    ref = SentenceTransformer(str(C.MODEL_DIR), device=device)
    theirs = ref.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    cos = (ours * theirs).sum(1) / (np.linalg.norm(ours, axis=1) * np.linalg.norm(theirs, axis=1))
    assert (cos > 0.9999).all(), cos
    print(f"encoder cross-check vs sentence-transformers: cos={cos.round(6).tolist()}")
    del ref
    return model, tokenizer


def check_overfit_and_timing(device, model, tokenizer):
    rows, cache = T.load_cache(13)
    index, _ = C.get_split(rows)
    tuples, _ = T.build_epoch_tuples(rows, index, 13, "random", 0, cache)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR)
    torch.manual_seed(13)

    fixed = tuples[:C.EFF_BATCH]
    micros = [fixed[i:i + C.MICRO] for i in range(0, len(fixed), C.MICRO)]
    model.train()
    overfit_losses = []
    for step in range(60):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for micro in micros:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = T.forward_loss(model, tokenizer, rows, micro, device)
            (loss / len(micros)).backward()
            total += loss.item() / len(micros)
        optimizer.step()
        overfit_losses.append(total)
    print(f"overfit 60 updates: loss {overfit_losses[0]:.4f} -> {overfit_losses[-1]:.4f}")
    assert overfit_losses[-1] < 0.2 * overfit_losses[0] or overfit_losses[-1] < 0.1

    # reload clean checkpoint for the timing probe
    model, tokenizer = C.load_base_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR)
    torch.manual_seed(13)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_warm = None
    for b in range(110):
        group = tuples[b * C.EFF_BATCH:(b + 1) * C.EFF_BATCH]
        ms = [group[i:i + C.MICRO] for i in range(0, len(group), C.MICRO)]
        if b == 10:
            torch.cuda.synchronize()
            t_warm = time.time()
        optimizer.zero_grad(set_to_none=True)
        for micro in ms:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = T.forward_loss(model, tokenizer, rows, micro, device)
            (loss / len(ms)).backward()
        optimizer.step()
    torch.cuda.synchronize()
    sec_per_update = (time.time() - t_warm) / 100
    report = {
        "overfit_losses": overfit_losses,
        "seconds_per_update_100_after_warmup": sec_per_update,
        "projected_seconds_per_run": sec_per_update * 1126,
        "projected_hours_10_runs": sec_per_update * 1126 * 10 / 3600,
        "projected_hours_15_runs": sec_per_update * 1126 * 15 / 3600,
        "peak_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
        "peak_memory_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
    }
    C.save_json(C.ROOT / "sanity_report.json", report)
    print(f"timing: {sec_per_update:.3f} s/update -> "
          f"{report['projected_hours_10_runs']:.2f} GPU-h for 10 runs; "
          f"peak alloc {report['peak_memory_allocated_gb']:.2f} GB, "
          f"reserved {report['peak_memory_reserved_gb']:.2f} GB")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = check_tuples()
    check_pilot_cases()
    model, tokenizer = check_encoder(device)
    check_overfit_and_timing(device, model, tokenizer)
    print(f"ALL SANITY CHECKS PASSED ({n} anchor tuples validated)")


if __name__ == "__main__":
    main()