"""Small explicit manifests, fingerprints and atomic writes. No training framework."""
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import tempfile
import uuid

import numpy as np
import torch
import common as C

SCHEMA=2

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while data:=f.read(4*1024**2):h.update(data)
    return h.hexdigest()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def writable(path):
    p=Path(path).resolve()
    # Protect all historical artifacts even if filesystem attributes are changed.
    historical=C.ARTIFACT_PROPOSAL.resolve()
    if p==historical or historical in p.parents:
        raise PermissionError(f'Historical artifacts are immutable: {p}')
    return p

def atomic_write(path,writer):
    p=writable(path);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=p.name+'.',suffix='.tmp',dir=p.parent)
    os.close(fd)
    try:
        writer(Path(tmp))
        # Windows FlushFileBuffers requires a writable descriptor.
        with open(tmp,'rb+') as f:f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def atomic_json(path,obj):
    atomic_write(path,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8'))

def atomic_torch(path,obj):atomic_write(path,lambda p:torch.save(obj,p))
def atomic_npy(path,array):
    def writer(p):
        with p.open('wb') as f:np.save(f,array,allow_pickle=False)
    atomic_write(path,writer)

def source_hashes():
    return {p.name:sha256(p) for p in sorted(C.ROOT.glob('*.py'))}

def environment():
    packages={}
    for n in ['torch','numpy','transformers','sentence-transformers','safetensors','scipy','scikit-learn','pandas','matplotlib']:
        try:packages[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:packages[n]=None
    return {'python':platform.python_version(),'executable':__import__('sys').executable,
            'platform':platform.platform(),'packages':packages,'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,
            'float32_matmul_precision':torch.get_float32_matmul_precision()}

def model_assets():
    return {p.relative_to(C.MODEL_DIR).as_posix():sha256(p) for p in sorted(C.MODEL_DIR.rglob('*')) if p.is_file()}

def protocol(arm,seed):
    if arm not in C.ARMS or seed not in C.SEEDS:raise ValueError('Unsupported original arm/seed')
    return {'arm':arm,'seed':seed,'epochs':C.EPOCHS,'max_length':C.MAXLEN,
            'effective_batch':C.EFF_BATCH,'microbatch':C.MICRO,'lr':C.LR,'tau':C.TAU,
            'optimizer':'AdamW','betas':[.9,.999],'weight_decay':.01,
            'precision':'bf16','negatives':4,'shortlist':20,
            'mixed_random_exclusion':'whole_shortlist','torch_seed':seed+C.ARM_CODE[arm],
            'model_revision':C.MODEL_REV,'model_assets':model_assets(),
            'train_sha256':sha256(C.TRAIN_CSV),'split_sha256':sha256(C.CACHE/'split.json'),
            'sampling_cache_sha256':{p.name:sha256(p) for p in [C.CACHE/f'anchor_order_{seed}.json',C.CACHE/f'positives_{seed}.json',C.CACHE/'lexical_pool.json',C.CACHE/'other_rows.json',C.CACHE/'ambiguous_copies.json']},
            'expected_updates':C.EPOCHS*math.ceil(9000/C.EFF_BATCH),
            'extensions':{}}

def initialize_run(directory,config,run_id=None):
    p=writable(directory);p.mkdir(parents=True,exist_ok=True)
    manifest=p/'manifest.json'
    if manifest.exists():
        m=C.load_json(manifest)
        if m.get('schema_version')!=SCHEMA or m['config']!=config or m['config_fingerprint']!=fingerprint(config):raise ValueError('Run configuration mismatch')
        if m['source_hashes']!=source_hashes() or m['environment']!=environment():raise ValueError('Run code/environment mismatch')
        return m
    if any(p.iterdir()):raise ValueError('Unmanifested directory cannot be adopted as a completed/new run')
    m={'schema_version':SCHEMA,'run_id':run_id or uuid.uuid4().hex,
       'config':config,'config_fingerprint':fingerprint(config),'status':'initialized',
       'source_hashes':source_hashes(),'environment':environment()}
    atomic_json(manifest,m);return m

def validate_progress(updates,losses,next_epoch,nanchors,counts,epochs=C.EPOCHS):
    expected=next_epoch*math.ceil(nanchors/C.EFF_BATCH)
    if not 0<=next_epoch<=epochs or updates!=expected or len(losses)!=updates:
        raise ValueError('Incomplete/inconsistent epoch progress')
    if not all(math.isfinite(x) for x in losses):raise ValueError('Nonfinite training losses')
    if sum(sum(v.values()) for v in counts.values())!=next_epoch*nanchors*4:
        raise ValueError('Negative count history inconsistent with completed epochs')

def rng_state():
    state=np.random.get_state()
    return {'python':random.getstate(),'numpy':[state[0],state[1].tolist(),state[2],state[3],state[4]],
            'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(state):
    random.setstate(state['python']);s=state['numpy']
    np.random.set_state((s[0],np.array(s[1],dtype=np.uint32),s[2],s[3],s[4]))
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state['torch_cuda']:
        if len(state['torch_cuda'])!=torch.cuda.device_count():raise ValueError('CUDA RNG device count mismatch')
        torch.cuda.set_rng_state_all([s.cpu() for s in state['torch_cuda']])

def save_resume(path,model,optimizer,config,progress):
    state={'schema_version':SCHEMA,'config':config,'config_fingerprint':fingerprint(config),
           'source_hashes':source_hashes(),'environment':environment(),'model':model.state_dict(),
           'optimizer':optimizer.state_dict(),'rng':rng_state(),**progress}
    atomic_torch(path,state)

def load_resume(path,model,optimizer,config,nanchors):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(state,dict) or state.get('schema_version')!=SCHEMA:
        raise ValueError('Unsupported legacy resume format; counters/counts/RNG unavailable')
    if state['config']!=config or state['config_fingerprint']!=fingerprint(config):raise ValueError('Resume config mismatch')
    if state['source_hashes']!=source_hashes() or state['environment']!=environment():raise ValueError('Resume code/environment mismatch')
    validate_progress(state['updates'],state['losses'],state['next_epoch'],nanchors,state['negative_intent_counts'])
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
    restore_rng(state['rng']);return state

def validate_training(directory,config=None):
    p=Path(directory);m=C.load_json(p/'manifest.json')
    if m.get('schema_version')!=SCHEMA or m.get('status') not in ['training_complete','evaluation_complete']:raise ValueError('Training is not committed complete')
    if config is not None and m['config']!=config:raise ValueError('Completed config mismatch')
    if m['source_hashes']!=source_hashes() or m['environment']!=environment():raise ValueError('Completed run code/environment mismatch; explicit reviewed reuse required')
    if m['config_fingerprint']!=fingerprint(m['config']):raise ValueError('Manifest config corrupted')
    meta=C.load_json(p/'final_metadata.json');log=C.load_json(p/'training_log.json')
    if meta['config']!=m['config'] or meta['updates']!=m['config']['expected_updates']:raise ValueError('Final checkpoint metadata inconsistent')
    validate_progress(log['updates'],log['losses'],C.EPOCHS,9000,log['negative_intent_counts'])
    for name in ['final.pt','training_log.json','final_metadata.json']:
        if sha256(p/name)!=m['artifacts'][name]:raise ValueError(f'Corrupt/incomplete artifact: {name}')
    return m

def embedding_identity(checkpoint,index,split='index'):
    return {'schema_version':SCHEMA,'checkpoint_sha256':sha256(checkpoint),
            'model_revision':C.MODEL_REV,'model_assets':model_assets(),
            'index_ids':list(map(int,index)),'train_sha256':sha256(C.TRAIN_CSV),
            'split_sha256':sha256(C.CACHE/'split.json'),'split':split,
            'max_length':C.MAXLEN,'pooling':'attention_mask_mean','normalization':'L2',
            'dtype':'float32','autocast':False,'batch_size':256,'environment':environment()}

def load_embeddings(path,identity):
    p=Path(path);meta=C.load_json(p.with_suffix('.json'))
    if meta['identity']!=identity or meta['sha256']!=sha256(p):raise ValueError('Stale/incompatible embedding cache')
    values=np.load(p,allow_pickle=False)
    if values.shape!=(len(identity['index_ids']),384) or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('Malformed embeddings')
    if not np.allclose(np.linalg.norm(values,axis=1),1,atol=2e-5):raise ValueError('Unnormalized embeddings')
    return values

def save_embeddings(path,values,identity,labels):
    atomic_npy(path,values)
    atomic_json(Path(path).with_suffix('.json'),{'identity':identity,'labels':labels,'sha256':sha256(path),'shape':list(values.shape)})
