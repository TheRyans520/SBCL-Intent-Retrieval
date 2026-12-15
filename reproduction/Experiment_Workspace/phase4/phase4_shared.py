"""Phase4 infrastructure. Strict train/index/validation-only data boundary."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

CODE=Path(__file__).resolve().parent;WORK=CODE.parent;ROOT=WORK.parent;OUT=ROOT/'Phase4_Experiments'
sys.path.insert(0,str(WORK/'experiment'))
import common as C
import integrity as I
import train as T
SEEDS=[13,29,43,71,101]
CONDITIONS={
 'original_random':{'label':'Original Random','h':None,'torch_offset':0,'tuple_key':'original'},
 'restricted_random':{'label':'Restricted Random','h':0,'torch_offset':0,'tuple_key':'h0'},
 'hard25':{'label':'Hard25','h':1,'torch_offset':0,'tuple_key':'h1'},
 'hard50':{'label':'Hard50','h':2,'torch_offset':0,'tuple_key':'h2'},
 'hard100_shared':{'label':'Hard100-Shared','h':4,'torch_offset':0,'tuple_key':'h4'},
 'hard100_legacy':{'label':'Hard100-Legacy','h':4,'torch_offset':1,'tuple_key':'h4'}}

def boundary(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.fsdecode(args[0])).resolve()
    if (C.ARTIFACT_PROPOSAL in p.parents or ROOT/'Phase2_Verification' in p.parents) and (p.name=='test.csv' or 'predictions_test' in p.name or 'test_order' in p.name or p.name=='test_embeddings.npy'):
        raise PermissionError(f'Phase4 official test access prohibited: {p}')
sys.addaudithook(boundary)

def now():return datetime.now(timezone.utc).isoformat()
def save(p,data):I.atomic_json(p,data)
def read(p):return C.load_json(p)
def data():
    rows=C.load_train();split=read(C.CACHE/'split.json');index,valid=C.get_split(rows)
    assert split['index']==index and split['valid']==valid and len(index)==9000 and len(valid)==1003
    return rows,index,valid
def arrays_digest(a):return hashlib.sha256(np.asarray(a,dtype='<i4').tobytes()).hexdigest()
def tuples_path(seed,key):return OUT/'tuples'/f'{key}_s{seed}.npz'
def core_hashes():
    return {n:I.sha256(CODE/n) for n in ['phase4_shared.py','samplers.py','training.py']}
def registry():
    r=read(OUT/'EXPERIMENT_REGISTRY.json');lock=read(OUT/'protocol_lock.json')
    if I.sha256(OUT/'EXPERIMENT_REGISTRY.json')!=lock['registry_sha256'] or I.sha256(OUT/'EXPERIMENT_PROTOCOL.md')!=lock['protocol_sha256']:
        raise ValueError('Locked protocol/registry changed')
    if core_hashes()!=lock['core_source_hashes']:raise ValueError('Frozen Phase4 training/sampler implementation changed')
    return r

def run_config(condition,seed,tuple_file):
    spec=CONDITIONS[condition];base=I.protocol('lexical' if spec['h']==4 else 'random',seed)
    base.update(arm=condition,torch_seed=seed+spec['torch_offset'],sampling_policy=spec,
        tuple_file=str(tuple_file),tuple_file_sha256=I.sha256(tuple_file),phase4_core_source_hashes=core_hashes(),
        stage='posthoc_controlled_followup',validation_only=True)
    return base
