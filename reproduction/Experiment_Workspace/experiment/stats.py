"""Statistics + error analysis over the finished runs.
Primary: lexical - random top-1 difference on the 3,080 test queries,
5 paired seeds; two-sided paired randomization test (10,000 swaps,
p=(1+b)/10001) and paired bootstrap 95% percentile CI (10,000 draws).
Stats RNG: numpy default_rng(7607), randomization draws then bootstrap draws.
"""
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

import common as C
from retrieval_metrics import aligned_predictions, metrics, rrf_order as fuse_rankings

N_DRAWS = 10_000
STATS_SEED = 7607


def load_preds(name, split="test"):
    path = C.RUNS / name / f"predictions_{split}.jsonl"
    rows=C.load_train()
    if split=='val':
        _,valid=C.get_split(rows);gold={q:rows[q]['category'] for q in valid}
    else:gold={q:r['category'] for q,r in enumerate(C.load_test())}
    return aligned_predictions(path,gold)


def run_metrics(name):
    p=C.RUNS/name/f'metrics_{name}.json'
    if not p.exists():p=C.RUNS/name/'metrics.json'
    return C.load_json(p)['results']


def full_order(name,split):
    p=C.RUNS/name/f'{name}_{split}_order.npy'
    if p.exists():return np.load(p,mmap_mode='r',allow_pickle=False)
    # Repaired evaluation retains small frozen query/index embeddings for RRF.
    import torch
    base=C.RUNS/name
    D=np.load(base/'index_embeddings.npy',allow_pickle=False)
    Q=np.load(base/f'{split}_embeddings.npy',allow_pickle=False)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with torch.inference_mode():score=(torch.from_numpy(Q).to(device)@torch.from_numpy(D).to(device).T).cpu().numpy()
    return C.rank_scores(score,D.shape[0])


def correct_matrix(arm, seeds, split="test"):
    return np.array([[rec["top1_correct"] for rec in load_preds(f"{arm}_s{s}", split)]
                     for s in seeds], dtype=np.float64)


def paired_stats(d_q, rng):
    """d_q: per-query mean (lexical-random) difference in pp."""
    n = len(d_q)
    t_obs = float(d_q.mean())
    b = 0
    boots = []
    for start in range(0, N_DRAWS, 1000):
        k = min(1000, N_DRAWS - start)
        signs = rng.integers(0, 2, size=(k, n)) * 2 - 1
        t_star = (signs * d_q).mean(1)
        b += int((np.abs(t_star) >= abs(t_obs) - 1e-12).sum())
        idx = rng.integers(0, n, size=(k, n))
        boots.append(d_q[idx].mean(1))
    p = (1 + b) / (N_DRAWS + 1)
    boots = np.concatenate(boots)
    ci = [float(x) for x in np.percentile(boots, [2.5, 97.5])]
    return {"mean_diff_pp": t_obs, "randomization_p": p,
            "bootstrap_ci95_pp": ci, "queries": n}


def mrr_of(name, split="test"):
    return float(np.mean([rec["rr10"] for rec in load_preds(name, split)]))


def rrf_ranking(order_a, order_b, n_docs):
    rank_a = np.empty_like(order_a)
    rank_b = np.empty_like(order_b)
    rows = np.arange(order_a.shape[0])[:, None]
    rank_a[rows, order_a] = np.arange(1, n_docs + 1)
    rank_b[rows, order_b] = np.arange(1, n_docs + 1)
    fused = 1.0 / (60 + rank_a) + 1.0 / (60 + rank_b)
    return C.rank_scores(fused, n_docs)


def main():
    rows = C.load_train()
    test = C.load_test()
    index, valid = C.get_split(rows)
    n = len(index)
    nq = len(test)
    gold = [r["category"] for r in test]
    cat = [r["category"] for r in rows]

    tfidf_m = C.load_json(C.CACHE / "tfidf_test_metrics.json")
    tfidf_order = np.load(C.CACHE / "tfidf_test_order.npy")
    frozen_m = run_metrics('frozen')['test']
    frozen_order = full_order('frozen','test')
    tfidf_ok = np.array(tfidf_m["correct_flags"], dtype=bool)
    overlap = set(tfidf_m["overlap_ids"])
    keep = np.array([k for k in range(nq) if k not in overlap])

    seeds = C.SEEDS
    rand_c = correct_matrix("random", seeds)
    lex_c = correct_matrix("lexical", seeds)
    has_mixed = all((C.RUNS / f"mixed_s{s}" / "predictions_test.jsonl").exists() for s in seeds)
    mixed_c = correct_matrix("mixed", seeds) if has_mixed else None

    out = {"test_queries": nq, "index": n, "seeds": seeds,
           "model_revision": C.MODEL_REV, "stats_rng_seed": STATS_SEED,
           "n_randomization_draws": N_DRAWS, "n_bootstrap_draws": N_DRAWS}

    # --- primary comparison ---
    diffs = [(lex_c[s].sum() - rand_c[s].sum()) / nq * 100 for s in range(len(seeds))]
    d_q = (lex_c.mean(0) - rand_c.mean(0)) * 100
    rng = np.random.default_rng(STATS_SEED)
    primary = paired_stats(d_q, rng)
    primary["per_seed_diff_pp"] = {str(s): float(d) for s, d in zip(seeds, diffs)}
    primary["sample_sd_pp"] = float(np.std(diffs, ddof=1))
    primary["lexical_acc_per_seed"] = {str(s): float(lex_c[i].mean()) for i, s in enumerate(seeds)}
    primary["random_acc_per_seed"] = {str(s): float(rand_c[i].mean()) for i, s in enumerate(seeds)}
    out["primary_lexical_minus_random"] = primary

    # repeat excluding index-overlap queries
    d_keep = d_q[keep]
    rng2 = np.random.default_rng(STATS_SEED)
    excl = paired_stats(d_keep, rng2)
    excl["per_seed_diff_pp"] = {
        str(s): float((lex_c[i, keep].sum() - rand_c[i, keep].sum()) / len(keep) * 100)
        for i, s in enumerate(seeds)}
    excl["sample_sd_pp"] = float(np.std(list(excl["per_seed_diff_pp"].values()), ddof=1))
    out["overlap_excluded"] = {"n_overlap": len(overlap), **excl}

    # --- system-level table ---
    tfidf_mrr = 0.0
    for k in range(nq):
        for rank, j in enumerate(tfidf_order[k, :10], start=1):
            if cat[index[j]] == gold[k]:
                tfidf_mrr += 1.0 / rank
                break
    systems = {"tfidf": {"top1_acc": tfidf_m["top1_acc"], "mrr10": tfidf_mrr / nq},
               "frozen": frozen_m}
    for arm in ["random", "lexical"] + (["mixed"] if has_mixed else []):
        accs = [float(correct_matrix(arm, [s])[0].mean()) for s in seeds]
        systems[arm] = {"top1_acc_per_seed": dict(zip(map(str, seeds), accs)),
                        "top1_acc_mean": float(np.mean(accs)),
                        "mrr10_per_seed": {str(s): mrr_of(f"{arm}_s{s}") for s in seeds}}
    rrf_order = rrf_ranking(tfidf_order, frozen_order, n)
    rrf_top1 = np.array([cat[index[rrf_order[k, 0]]] == gold[k] for k in range(nq)])
    rrf_mrr = 0.0
    for k in range(nq):
        for rank, j in enumerate(rrf_order[k, :10], start=1):
            if cat[index[j]] == gold[k]:
                rrf_mrr += 1.0 / rank
                break
    systems["rrf_k60"] = {"top1_acc": float(rrf_top1.mean()), "mrr10": rrf_mrr / nq}
    out["systems"] = systems

    # frozen -> random (fine-tuning effect)
    frozen_c = np.array([rec["top1_correct"] for rec in load_preds("frozen")], dtype=np.float64)
    out["finetuning_effect_random_minus_frozen_pp"] = {
        str(s): float((rand_c[i].mean() - frozen_c.mean()) * 100) for i, s in enumerate(seeds)}

    # --- subsets by TF-IDF success ---
    subsets = {}
    for name, mask in [("tfidf_correct", tfidf_ok), ("tfidf_wrong", ~tfidf_ok)]:
        entry = {"size": int(mask.sum())}
        for arm in ["random", "lexical"] + (["mixed"] if has_mixed else []):
            cm = correct_matrix(arm, seeds)
            entry[arm] = {str(s): float(cm[i, mask].mean()) for i, s in enumerate(seeds)}
            entry[arm]["mean"] = float(cm[:, mask].mean())
        subsets[name] = entry
    out["subsets"] = subsets

    # --- win/loss transitions ---
    lex_b = lex_c.astype(bool)
    rand_b = rand_c.astype(bool)
    transitions = {}
    for i, s in enumerate(seeds):
        win = lex_b[i] & ~rand_b[i]
        loss = rand_b[i] & ~lex_b[i]
        entry = {"wins": int(win.sum()), "losses": int(loss.sum()),
                 "both_correct": int((lex_b[i] & rand_b[i]).sum()),
                 "both_wrong": int((~lex_b[i] & ~rand_b[i]).sum()),
                 "wins_minus_losses_over_n_pp": float((win.sum() - loss.sum()) / nq * 100)}
        for name, mask in [("tfidf_correct", tfidf_ok), ("tfidf_wrong", ~tfidf_ok)]:
            entry[name] = {"wins": int((win & mask).sum()), "losses": int((loss & mask).sum())}
        transitions[str(s)] = entry
    out["transitions"] = transitions

    # seed-13 lowest-ID case in each nonempty direction
    lex13 = load_preds("lexical_s13")
    rand13 = load_preds("random_s13")
    cases = {}
    for direction, cond in [("win_lexical_only", lambda l, r: l["top1_correct"] and not r["top1_correct"]),
                            ("loss_random_only", lambda l, r: r["top1_correct"] and not l["top1_correct"])]:
        for k in range(nq):
            if cond(lex13[k], rand13[k]):
                cases[direction] = {
                    "query_id": k, "query": test[k]["text"], "gold": gold[k],
                    "lexical_top1": lex13[k]["top10"][0],
                    "random_top1": rand13[k]["top10"][0],
                }
                break
    out["seed13_cases"] = cases

    # --- negative-intent concentration ---
    concentration = {}
    top_pairs = {}
    for arm in ["random", "lexical"] + (["mixed"] if has_mixed else []):
        per_seed = {}
        agg = Counter()
        for s in seeds:
            log = C.load_json(C.RUNS / f"{arm}_s{s}" / "training_log.json")
            counts = log["negative_intent_counts"]
            shares = {}
            for intent, ctr in counts.items():
                total = sum(ctr.values())
                shares[intent] = {"total_draws": total,
                                  "max_share": max(ctr.values()) / total,
                                  "top_intent": max(ctr, key=ctr.get)}
                for neg_intent, cnt in ctr.items():
                    agg[(intent, neg_intent)] += cnt
            per_seed[str(s)] = {
                "mean_max_share": float(np.mean([v["max_share"] for v in shares.values()])),
                "weighted_max_share": float(sum(v["max_share"] * v["total_draws"]
                                                for v in shares.values()) /
                                            sum(v["total_draws"] for v in shares.values())),
                "max_max_share": float(max(v["max_share"] for v in shares.values())),
                "per_intent": shares,
            }
        concentration[arm] = per_seed
        top_pairs[arm] = [{"anchor_intent": a, "negative_intent": b, "draws": c}
                          for (a, b), c in agg.most_common(15)]
    out["negative_concentration"] = concentration
    out["top_negative_pairs"] = top_pairs

    # directed first-hit errors, seed 13, vs frequent negative pairs
    error_pairs = {}
    for arm in ["random", "lexical"]:
        ctr = Counter()
        for rec in load_preds(f"{arm}_s13"):
            if not rec["top1_correct"]:
                ctr[(rec["gold"], rec["top10"][0]["label"])] += 1
        error_pairs[arm] = [{"gold": a, "predicted": b, "count": c}
                            for (a, b), c in ctr.most_common(15)]
        freq = {(p["anchor_intent"], p["negative_intent"]) for p in top_pairs[arm][:10]}
        err = {(a, b) for (a, b), _ in ctr.most_common(10)}
        error_pairs[arm + "_overlap_top10"] = sorted(freq & err)
    out["seed13_directed_errors"] = error_pairs

    # --- validation (protocol check) ---
    # Derive both baseline splits and all trained splits by query ID; no hard-coded counts.
    descriptive={}
    for sp in ['val','test']:
        qids=valid if sp=='val' else list(range(nq))
        goldsp={q:rows[q]['category'] for q in qids} if sp=='val' else {q:test[q]['category'] for q in qids}
        descriptive[sp]={name:metrics(load_preds(name,sp)) for name in ['frozen']+[f'{a}_s{s}' for a in ['random','lexical']+(['mixed'] if has_mixed else []) for s in seeds]}
        tf=np.load(C.CACHE/f'tfidf_{sp}_order.npy',mmap_mode='r',allow_pickle=False)
        frozen=full_order('frozen',sp)
        fusion=fuse_rankings(tf,frozen)
        for name,order in [('tfidf',tf),('rrf_k60',fusion)]:
            recs=[]
            for k,q in enumerate(qids):
                hits=[{'row':index[j],'label':cat[index[j]]} for j in order[k,:10]]
                recs.append({'query_id':q,'gold':goldsp[q],'top10':hits})
            descriptive[sp][name]=metrics(recs)
    out['validation']=descriptive['val']
    out['descriptive_metrics']=descriptive
    out['evidence']={'source_runs':str(C.RUNS),'query_alignment':'explicit query IDs with gold and coverage validation',
        'historical_source':C.ARTIFACT_PROPOSAL in C.RUNS.parents,
        'statistical_procedure':'seed7607; query paired across five seeds; interleave 1000 sign and 1000 bootstrap draws ten times',
        'sanity_claims':'not inferred from existence of result files'}

    C.save_json(C.ROOT / "results.json", out)
    print("results.json written")
    print("primary:", json.dumps(primary, indent=1))
    print("systems:", json.dumps({k: {kk: vv for kk, vv in v.items()
                                       if kk in ("top1_acc", "top1_acc_mean", "mrr10")}
                                  for k, v in systems.items()}, indent=1))


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument('--runs-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();C.RUNS=args.runs_root.resolve();C.ROOT=args.output.resolve()
    main()
