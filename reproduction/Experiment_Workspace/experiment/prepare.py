"""Build all deterministic caches: split, positives, anchor orders, lexical pools,
TF-IDF rankings for validation/test. No torch needed.

RNG scheme (documented in report):
  anchor order  random.Random(seed)
  positives     random.Random(seed + 1_000_000)
  negatives     random.Random(seed + 2_000_000 + arm_code*100 + epoch)
"""
from collections import defaultdict
import argparse
from pathlib import Path

import numpy as np

import common as C
import integrity as I


def main():
    C.CACHE.mkdir(parents=True, exist_ok=True)
    rows = C.load_train()
    test = C.load_test()
    index, valid = C.get_split(rows)
    assert len(index) == 9000 and len(valid) == 1003
    print("split:", len(index), len(valid))

    norm = [C.pilot.normalize(r["text"]) for r in rows]
    cat = [r["category"] for r in rows]

    intent_rows = defaultdict(list)
    for i in index:
        intent_rows[cat[i]].append(i)
    other_rows = {}
    for label, ids in intent_rows.items():
        own = set(ids)
        other_rows[label] = [i for i in index if i not in own]

    groups = defaultdict(list)
    for i in index:
        groups[norm[i]].append(i)
    ambiguous_copies = {}
    for key, ids in groups.items():
        if len({cat[i] for i in ids}) > 1:
            ambiguous_copies[key] = ids
    print("ambiguous groups in index:", len(ambiguous_copies))

    C.save_json(C.CACHE / "split.json", {
        "index": index, "valid": valid,
        "train_sha256": C.EXPECTED_SHA,
        "test_sha256": __import__("hashlib").sha256(C.TEST_CSV.read_bytes()).hexdigest(),
        "model_revision": C.MODEL_REV,
    })
    C.save_json(C.CACHE / "intent_rows.json", dict(intent_rows))
    C.save_json(C.CACHE / "other_rows.json", other_rows)
    C.save_json(C.CACHE / "ambiguous_copies.json", ambiguous_copies)

    # Positives and anchor orders, shared across arms within a seed.
    for seed in C.SEEDS:
        rp = C.rng_positive(seed)
        positives = {}
        for a in index:
            cands = [i for i in intent_rows[cat[a]]
                     if i != a and norm[i] != norm[a]]
            assert cands, f"anchor {a} has no eligible positive"
            positives[a] = rp.choice(cands)
        ra = C.rng_anchor(seed)
        orders = []
        for _ in range(C.EPOCHS):
            order = list(index)
            ra.shuffle(order)
            orders.append(order)
        C.save_json(C.CACHE / f"positives_{seed}.json", positives)
        C.save_json(C.CACHE / f"anchor_order_{seed}.json", orders)
        print(f"seed {seed}: positives + anchor orders cached")

    # TF-IDF scorer on the index (identical to pilot).
    score = C.pilot.build_scorer(rows, index)
    n = len(index)

    pos = {row_id: k for k, row_id in enumerate(index)}

    def tfidf_orders(texts, tag):
        orders = np.empty((len(texts), n), dtype=np.int32)
        for k, text in enumerate(texts):
            s = score(text)
            arr = np.zeros(n, dtype=np.float64)
            for j, v in s.items():
                arr[pos[j]] = v
            orders[k] = C.rank_scores(arr, n)
            if (k + 1) % 500 == 0:
                print(f"  tfidf {tag}: {k+1}/{len(texts)}")
        return orders

    # Lexical top-20 pool per anchor: other-intent, not a normalized copy.
    pools = {}
    for k, a in enumerate(index):
        banned = set(ambiguous_copies.get(norm[a], []))
        eligible = [j for j in other_rows[cat[a]] if j not in banned]
        s = score(rows[a]["text"])
        ranked = sorted(eligible, key=lambda j: (-round(s.get(j, 0.0), 12), j))
        pool = ranked[:20]
        assert len(pool) == 20
        assert all(cat[j] != cat[a] for j in pool)
        pools[a] = pool
        if (k + 1) % 1000 == 0:
            print(f"  lexical pool: {k+1}/{n}")
    C.save_json(C.CACHE / "lexical_pool.json", pools)

    # TF-IDF rankings + metrics for validation and test.
    index_norm = {norm[i] for i in index}
    for tag, texts, gold_ids in [
        ("val", [rows[i]["text"] for i in valid], valid),
        ("test", [r["text"] for r in test], None),
    ]:
        orders = tfidf_orders(texts, tag)
        np.save(C.CACHE / f"tfidf_{tag}_order.npy", orders)
        top1 = orders[:, 0]
        if tag == "val":
            gold = [cat[i] for i in gold_ids]
            hits = sum(cat[index[t]] == g for t, g in zip(top1, gold))
            print("tfidf val top1:", hits, "/", len(gold))
            assert hits == 698, "pilot validation not reproduced"
            err = [valid[k] for k in range(len(valid))
                   if cat[index[top1[k]]] != cat[valid[k]]]
            C.save_json(C.CACHE / "tfidf_val_errors.json", err)
        else:
            gold = [r["category"] for r in test]
            correct = [cat[index[t]] == g for t, g in zip(top1, gold)]
            overlap = [k for k, r in enumerate(test) if C.pilot.normalize(r["text"]) in index_norm]
            C.save_json(C.CACHE / "tfidf_test_metrics.json", {
                "queries": len(test), "correct": sum(correct),
                "top1_acc": sum(correct) / len(test),
                "correct_flags": correct, "overlap_ids": overlap,
            })
            print("tfidf test top1:", sum(correct), "/", len(test),
                  "| overlap queries:", len(overlap))
    print("prepare done")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description='Build original-protocol caches into an explicit NEW writable directory')
    parser.add_argument('--cache-output',type=Path,required=True)
    args=parser.parse_args();C.CACHE=I.writable(args.cache_output)
    main()
