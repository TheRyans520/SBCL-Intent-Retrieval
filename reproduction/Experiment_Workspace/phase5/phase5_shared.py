"""Independent Phase5 namespace; immutable Phase4 tuple sources, no test reads."""
from datetime import datetime,timezone
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
CODE=Path(__file__).resolve().parent;WORK=CODE.parent;ROOT=WORK.parent;OUT=ROOT/'Phase5_Experiments';P4=ROOT/'Phase4_Experiments'
sys.path.insert(0,str(WORK/'experiment'))
import common as C
import integrity as I
import train as T
SEEDS=[13,29,43,71,101]
CONDITIONS={'vanilla':{'label':'Vanilla Mixed','h':2},'sbcl':{'label':'SBCL','h':2},'uniform':{'label':'Uniform Attenuation','h':2}}

def boundary(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        p=Path(os.fsdecode(args[0])).resolve()
        if (C.ARTIFACT_PROPOSAL in p.parents or ROOT/'Phase2_Verification' in p.parents) and (p.name=='test.csv' or 'predictions_test' in p.name or 'test_order' in p.name or p.name=='test_embeddings.npy'):
            raise PermissionError(f'Phase5 official test access prohibited: {p}')
sys.addaudithook(boundary)
def now():return datetime.now(timezone.utc).isoformat()
def save(p,data):I.atomic_json(p,data)
def read(p):return C.load_json(p)
def data():
    rows=C.load_train();index,valid=C.get_split(rows);split=read(C.CACHE/'split.json')
    assert index==split['index'] and valid==split['valid'] and len(index)==9000 and len(valid)==1003
    return rows,index,valid
def arrays_digest(a):return hashlib.sha256(np.asarray(a,dtype='<i4').tobytes()).hexdigest()
def state_digest(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        h.update(key.encode());h.update(str(value.dtype).encode());h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def core_hashes():return {n:I.sha256(CODE/n) for n in ['phase5_shared.py','losses.py','training.py','calibration.py']}
def registry():
    r=read(OUT/'EXPERIMENT_REGISTRY.json');lock=read(OUT/'protocol_lock.json')
    assert I.sha256(OUT/'EXPERIMENT_REGISTRY.json')==lock['registry_sha256'] and I.sha256(OUT/'EXPERIMENT_PROTOCOL.md')==lock['protocol_sha256']
    assert core_hashes()==lock['core_source_hashes']
    assert I.sha256(OUT/'calibration.json')==lock['calibration_sha256']
    return r
def p4_registry():
    r=read(P4/'EXPERIMENT_REGISTRY.json');lock=read(P4/'protocol_lock.json')
    assert I.sha256(P4/'EXPERIMENT_REGISTRY.json')==lock['registry_sha256']
    assert I.sha256(P4/'EXPERIMENT_PROTOCOL.md')==lock['protocol_sha256']
    return r
def tuple_source(seed):
    e=next(e for e in p4_registry()['runs'] if e['condition']=='hard50' and e['seed']==seed)
    path=Path(e['config']['tuple_file']);assert I.sha256(path)==e['config']['tuple_file_sha256']
    a=np.load(path,allow_pickle=False)['tuples'];assert arrays_digest(a)==e['tuple_content_sha256']
    return e,path,a
