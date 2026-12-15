"""Phase6 frozen evaluation namespace. No training or old-phase audit hooks imported."""
from pathlib import Path
from datetime import datetime,timezone
import sys
import hashlib
import numpy as np
import pandas as pd
CODE=Path(__file__).resolve().parent;WORK=CODE.parent;ROOT=WORK.parent;OUT=ROOT/'Phase6_Evaluation'
sys.path.insert(0,str(WORK/'experiment'))
import common as C
import integrity as I
SEEDS=[13,29,43,71,101];METHODS=['vanilla','uniform','sbcl','original_random','restricted_random']
LABELS={'vanilla':'Vanilla Mixed','uniform':'Uniform Attenuation','sbcl':'SBCL','original_random':'Original Random','restricted_random':'Restricted Random'}
def read(p):return C.load_json(p)
def save(p,x):I.atomic_json(p,x)
def now():return datetime.now(timezone.utc).isoformat()
def table(name,x):
    f=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x);I.atomic_write(OUT/name,lambda p:f.to_csv(p,index=False));return f
def train_data():
    rows=C.load_train();index,valid=C.get_split(rows);assert len(index)==9000 and len(valid)==1003
    return rows,index,valid
def registry():
    r=read(OUT/'EXPERIMENT_REGISTRY.json');lock=read(OUT/'freeze_lock.json')
    for name,sha in lock['definition_sha256'].items():assert I.sha256(OUT/name)==sha,f'Frozen definition changed: {name}'
    return r
def ready():
    registry();v=read(OUT/'phase5_verification.json');assert v['status']=='passed', 'Phase5 verification gate not passed'
def test_data():
    ready();r=registry();assert I.sha256(C.TEST_CSV)==r['dataset']['test_sha256']
    rows=C.load_test();assert len(rows)==3080 and len({q['category'] for q in rows})==77;return rows
def softmax(z):
    v=np.exp(z-z.max(axis=1,keepdims=True));return v/v.sum(axis=1,keepdims=True)
def weighted(z,w):return softmax(z+np.log([1,w[0],w[0],w[1],w[1]]))
def signal(p,n):
    z=np.column_stack([p,n])/.05
    return {'loss':np.logaddexp.reduce(z,axis=1)-z[:,0],'margin':p-n.max(axis=1)}
def describe(x):
    x=np.asarray(x);return {'mean':float(x.mean()),'sd':float(x.std(ddof=1)),**{f'q{int(q*100):02d}':float(np.quantile(x,q)) for q in [.01,.05,.25,.5,.75,.95,.99]}}
def state_digest(state):
    h=hashlib.sha256()
    for key,v in sorted(state.items()):h.update(key.encode());h.update(str(v.dtype).encode());h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
