"""Analysis helpers; all evidence stays inside train/index/validation."""
import sys
import numpy as np
import pandas as pd
import phase5_shared as P
sys.path.append(str(P.ROOT/'Phase3_Analysis/src'))
from shared import signal,describe
from m04_geometry import geometry

def context():
    rows,index,valid=P.data();labels=sorted({r['category'] for r in rows});lid={l:k for k,l in enumerate(labels)}
    pos={r:k for k,r in enumerate(index)};y=np.array([lid[rows[i]['category']] for i in index])
    return rows,index,valid,labels,pos,y

def frozen(split='index'):
    p=P.ROOT/f'Phase2_Verification/embeddings/frozen/{split}_embeddings.npy';m=P.read(p.with_suffix('.json'))
    assert P.I.sha256(p)==m['sha256'];a=np.load(p,allow_pickle=False)
    rows,index,valid=P.data();ids=index if split=='index' else valid
    assert m['identity']['index_ids']==ids and m['labels']==[rows[i]['category'] for i in ids]
    return a

def table(name,rows):
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    P.I.atomic_write(P.OUT/'tables'/name,lambda p:frame.to_csv(p,index=False));return frame

def positions(a,pos):return np.array([pos[int(i)] for i in np.asarray(a).ravel()],dtype=np.int32).reshape(np.shape(a))

def distinct(labels):return 1+(np.diff(np.sort(labels,axis=-1),axis=-1)!=0).sum(axis=-1)
