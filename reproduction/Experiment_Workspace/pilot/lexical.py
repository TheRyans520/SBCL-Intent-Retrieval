"""Usage: python3 pilot/lexical.py path/to/banking_data/train.csv
Only the official training CSV is needed. Scores use binary relevance by intent.
"""
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def normalize(text):
    return " ".join(text.lower().split())


def features(text):
    words = re.findall(r"(?u)\b\w\w+\b", text.lower())
    return Counter(words + [" ".join(pair) for pair in zip(words, words[1:])])


def split_rows(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[normalize(row["text"])].append(i)
    by_label = defaultdict(list)
    for key, ids in groups.items():
        labels = {rows[i]["category"] for i in ids}
        if len(labels) == 1:  # Ambiguous groups stay in the index.
            by_label[labels.pop()].append(key)
    rng = random.Random(7607)
    valid = set()
    for label in sorted(by_label):
        keys = sorted(by_label[label])
        rng.shuffle(keys)
        for key in keys[:round(len(keys) * 0.10)]:
            valid.update(groups[key])
    index = sorted(set(range(len(rows))) - valid)
    return index, sorted(valid)


def build_scorer(rows, index):
    bags = {i: features(rows[i]["text"]) for i in index}
    df = Counter()
    for bag in bags.values():
        df.update(bag.keys())
    idf = {t: 1 + math.log((1 + len(index)) / (1 + n)) for t, n in df.items()}

    def vector(bag):
        weighted = {t: n * idf[t] for t, n in bag.items() if t in idf}
        norm = math.sqrt(sum(v*v for v in weighted.values()))
        return {t: v / norm for t, v in weighted.items()}

    postings = defaultdict(list)
    for i, bag in bags.items():
        for token, weight in vector(bag).items():
            postings[token].append((i, weight))
    def score(text):
        scores = defaultdict(float)
        for token, weight in vector(features(text)).items():
            for j, value in postings[token]:
                scores[j] += value * weight
        return scores

    return score


def main(path, summary=None):
    print("Input SHA256:", hashlib.sha256(path.read_bytes()).hexdigest())
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index, valid = split_rows(rows)
    score = build_scorer(rows, index)
    pairs = Counter()
    exchange_errors = []
    for i in valid:
        scores = score(rows[i]["text"])
        j = min(scores, key=lambda x: (-round(scores[x], 12), x)) if scores else index[0]
        direction = rows[i]["category"], rows[j]["category"]
        pairs[direction] += 1
        if direction == ("card_payment_wrong_exchange_rate", "wrong_exchange_rate_for_cash_withdrawal"):
            exchange_errors.append({"query_id": i, "match_id": j, "query": rows[i]["text"], "match": rows[j]["text"]})
    hits = sum(n for (a, b), n in pairs.items() if a == b)
    print("Index, validation, correct, errors:", len(index), len(valid), hits, len(valid) - hits)
    if summary:
        record = {"split": "validation", "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "index": len(index), "queries": len(valid), "correct": hits,
                  "exchange_errors": exchange_errors}
        summary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Most frequent directed errors:")
    for (a, b), n in sorted(pairs.items(), key=lambda v: (-v[1], v[0])):
        if a != b and n >= 4:
            print(a, "->", b, n)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
