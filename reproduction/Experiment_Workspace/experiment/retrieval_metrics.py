"""Shared ID alignment, relevance metrics and historical RRF tie policy."""
import json
import math
from pathlib import Path
import numpy as np

def aligned_predictions(path,gold_by_id):
    rows={}
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line);qid=r['query_id']
            if type(qid) is not int or qid in rows or qid not in gold_by_id:raise ValueError('Duplicate/unexpected query ID')
            if r['gold']!=gold_by_id[qid]:raise ValueError('Gold label mismatch')
            hits=r['top10']
            if len(hits)!=10 or len({h['row'] for h in hits})!=10:raise ValueError('Invalid top10 candidates')
            correct=hits[0]['label']==r['gold']
            rank=next((i for i,h in enumerate(hits,1) if h['label']==r['gold']),0)
            if r['top1_correct']!=correct or r['rr10']!=(1/rank if rank else 0):raise ValueError('Stored correctness/RR mismatch')
            rows[qid]=r
    if set(rows)!=set(gold_by_id):raise ValueError('Incomplete query coverage')
    return [rows[q] for q in sorted(gold_by_id)]

def metrics(records):
    if not records:raise ValueError('Empty prediction set')
    ranks=[next((i for i,h in enumerate(r['top10'],1) if h['label']==r['gold']),0) for r in records]
    n=len(ranks);correct=sum(r==1 for r in ranks)
    return {'queries':n,'correct':correct,'top1_acc':correct/n,
            'acc3':sum(0<r<=3 for r in ranks)/n,'acc5':sum(0<r<=5 for r in ranks)/n,
            'mrr10':math.fsum(1/r if r else 0 for r in ranks)/n}

def rrf_order(a,b):
    """One-based full ranks, k=60, round12 and original index order ties."""
    ra=np.argsort(a,axis=1)+1;rb=np.argsort(b,axis=1)+1
    scores=1/(60.+ra)+1/(60.+rb)
    return np.argsort(-np.round(scores,12),axis=1,kind='stable')
