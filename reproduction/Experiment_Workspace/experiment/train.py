"""One training run: --arm random|lexical|mixed --seed N.
InfoNCE with 1 positive + 4 explicit negatives, no in-batch negatives.
Effective batch 16 anchors = microbatch 4 x 4 accumulation, bf16 autocast,
AdamW 2e-5 (PyTorch defaults: betas 0.9/0.999, wd 0.01), tau 0.05, 2 epochs.
"""
import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

import common as C
import integrity as I


def draw_uniform(rng, pool, banned, k):
    out, seen = [], set()
    while len(out) < k:
        j = pool[rng.randrange(len(pool))]
        if j in banned or j in seen:
            continue
        seen.add(j)
        out.append(j)
    return out


def draw_negatives(arm, rng, pool, other, banned):
    if arm == "random":
        return draw_uniform(rng, other, banned, 4)
    if arm == "lexical":
        return rng.sample(pool, 4)
    if arm != 'mixed':
        raise ValueError(f'Unknown sampler: {arm}')
    first = rng.sample(pool, 2)
    rest = draw_uniform(rng, other, banned | set(pool), 2)
    return first + rest


def build_epoch_tuples(rows, index, seed, arm, epoch, cache):
    order = cache["orders"][epoch]
    positives = cache["positives"]
    pools = cache["pools"]
    other_rows = cache["other_rows"]
    copies = cache["copies"]
    norm = cache["norm"]
    cat = cache["cat"]
    rng = C.rng_negative(seed, arm, epoch)
    tuples = []
    neg_counts = defaultdict(Counter)
    for a in order:
        banned = set(copies.get(norm[a], []))
        negs = draw_negatives(arm, rng, pools[str(a)], other_rows[cat[a]], banned)
        assert len(set(negs)) == 4
        p = positives[str(a)]
        assert cat[p] == cat[a] and norm[p] != norm[a]
        for n in negs:
            assert cat[n] != cat[a] and norm[n] != norm[a]
            neg_counts[cat[a]][cat[n]] += 1
        tuples.append((a, p, negs))
    return tuples, neg_counts


def microbatch_texts(rows, group):
    texts = []
    for a, p, negs in group:
        texts.append(rows[a]["text"])
        texts.append(rows[p]["text"])
        texts.extend(rows[n]["text"] for n in negs)
    return texts


def forward_loss(model, tokenizer, rows, group, device):
    texts = microbatch_texts(rows, group)
    enc = tokenizer(texts, padding=True, truncation=True,
                     max_length=C.MAXLEN, return_tensors="pt").to(device)
    hidden = model(**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    emb = torch.nn.functional.normalize(pooled, p=2, dim=1)
    emb = emb.view(len(group), 6, -1)
    q, cand = emb[:, 0], emb[:, 1:]
    logits = torch.bmm(cand, q.unsqueeze(2)).squeeze(2) / C.TAU
    labels = torch.zeros(len(group), dtype=torch.long, device=device)
    return torch.nn.functional.cross_entropy(logits, labels)


def load_cache(seed):
    rows = C.load_train()
    return rows, {
        "orders": C.load_json(C.CACHE / f"anchor_order_{seed}.json"),
        "positives": C.load_json(C.CACHE / f"positives_{seed}.json"),
        "pools": C.load_json(C.CACHE / "lexical_pool.json"),
        "other_rows": C.load_json(C.CACHE / "other_rows.json"),
        "copies": C.load_json(C.CACHE / "ambiguous_copies.json"),
        "norm": [C.pilot.normalize(r["text"]) for r in rows],
        "cat": [r["category"] for r in rows],
    }


def accumulated_step(model, optimizer, groups, loss_function):
    """Average per-anchor gradients, including a final partial effective batch."""
    total=sum(len(g) for g in groups)
    if not total:raise ValueError('Empty update')
    optimizer.zero_grad(set_to_none=True)
    batch_loss=0.0
    for micro in groups:
        loss=loss_function(micro)
        weight=len(micro)/total
        (loss*weight).backward()
        batch_loss+=float(loss.detach())*weight
    optimizer.step()
    return batch_loss


def run_training(arm, seed, device, out_dir, smoke=0):
    out_dir=I.writable(out_dir)
    config=I.protocol(arm,seed)
    if not smoke:
        manifest=I.initialize_run(out_dir,config)
        if manifest['status'] in ['training_complete','evaluation_complete']:
            return I.validate_training(out_dir,config)
        if (out_dir/'epoch1.pt').exists():
            raise ValueError('Legacy epoch1.pt cannot be resumed reliably')
    rows, cache = load_cache(seed)
    index, _ = C.get_split(rows)
    model, tokenizer = C.load_base_model(device)
    torch.manual_seed(seed + C.ARM_CODE[arm])
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "final.pt"
    start_epoch = 0
    ckpt = out_dir / "resume.pt"
    epochs = C.EPOCHS if not smoke else 1
    losses, neg_counts = [], defaultdict(Counter)
    updates = 0
    previous_seconds=0.0
    if ckpt.exists() and not smoke:
        state=I.load_resume(ckpt,model,optimizer,config,len(index))
        start_epoch=state['next_epoch'];updates=state['updates'];losses=state['losses']
        previous_seconds=state['seconds_total']
        neg_counts=defaultdict(Counter,{k:Counter(v) for k,v in state['negative_intent_counts'].items()})
    elif final_path.exists() and not smoke:
        raise ValueError('Uncommitted final checkpoint; inspect instead of treating it as complete')
    if not smoke:
        manifest['status']='training';I.atomic_json(out_dir/'manifest.json',manifest)
    timed = []
    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        tuples, counts = build_epoch_tuples(rows, index, seed, arm, epoch, cache)
        for intent, ctr in counts.items():
            neg_counts[intent].update(ctr)
        if smoke:
            tuples = tuples[:smoke]
        model.train()
        n_batches = math.ceil(len(tuples) / C.EFF_BATCH)
        for b in range(n_batches):
            group16 = tuples[b * C.EFF_BATCH:(b + 1) * C.EFF_BATCH]
            micros = [group16[i:i + C.MICRO] for i in range(0, len(group16), C.MICRO)]
            if updates == 10 and str(device).startswith('cuda'):
                torch.cuda.synchronize()
                t_warm = time.time()
            def loss_fn(micro):
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):
                    return forward_loss(model,tokenizer,rows,micro,device)
            batch_loss=accumulated_step(model,optimizer,micros,loss_fn)
            losses.append(batch_loss)
            updates += 1
            if updates == 110 and timed == [] and 't_warm' in locals():
                torch.cuda.synchronize()
                timed.append(time.time() - t_warm)
            if (updates % 100) == 0:
                print(f"  {arm} s{seed} epoch{epoch+1} update {updates}: "
                      f"loss {sum(losses[-100:]) / 100:.4f}", flush=True)
        if not smoke:
            counts_dict={k:dict(v) for k,v in neg_counts.items()}
            I.validate_progress(updates,losses,epoch+1,len(index),counts_dict)
            I.save_resume(ckpt,model,optimizer,config,{'next_epoch':epoch+1,'updates':updates,
                'losses':losses,'negative_intent_counts':counts_dict,
                'seconds_total':previous_seconds+time.time()-t_start})
    if str(device).startswith('cuda'):torch.cuda.synchronize()
    total = previous_seconds + time.time() - t_start

    if smoke:
        return {"losses": losses, "updates": updates}

    log = {
        "arm": arm, "seed": seed, "updates": updates,
        "expected_updates": 2 * math.ceil(len(index) / C.EFF_BATCH),
        "losses": losses,
        "final_loss_mean_last50": sum(losses[-50:]) / 50,
        "seconds_total": total,
        "seconds_per_update_100_after_warmup": (timed[0] / 100) if timed else None,
        "peak_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30 if str(device).startswith('cuda') else None,
        "peak_memory_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if str(device).startswith('cuda') else None,
        "negative_intent_counts": {k: dict(v) for k, v in neg_counts.items()},
        "torch": torch.__version__,
    }
    I.validate_progress(updates,losses,C.EPOCHS,len(index),log['negative_intent_counts'])
    if updates!=config['expected_updates']:raise ValueError('Final budget mismatch')
    I.atomic_torch(final_path,model.state_dict())
    C.save_json(out_dir / 'final_metadata.json',{'schema_version':I.SCHEMA,'config':config,'updates':updates})
    C.save_json(out_dir / "training_log.json", log)
    manifest['artifacts']={name:I.sha256(out_dir/name) for name in ['final.pt','training_log.json','final_metadata.json']}
    manifest['status']='training_complete';I.atomic_json(out_dir/'manifest.json',manifest)
    print(f"{out_dir.name}: done, {updates} updates, {total:.0f}s, "
          f"final loss {log['final_loss_mean_last50']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=C.ARMS)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    assert args.seed in C.SEEDS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = C.RUNS / f"{args.arm}_s{args.seed}"
    run_training(args.arm, args.seed, device, out, smoke=args.smoke)


if __name__ == "__main__":
    main()
