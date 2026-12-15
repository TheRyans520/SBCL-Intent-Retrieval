"""Portable path binding around preserved optimization functions; no new method."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import argparse,ast,copy,gc,hashlib,importlib.util,json,math,sys,time,types
import numpy as np
import pandas as pd
import torch
from .core import ROOT,ORIGINAL,select,modules,losses,entries,sha

class Budget(ast.NodeTransformer):
    def __init__(self,n):self.n=n;self.b=math.ceil(n/16)
    def visit_Constant(self,node):
        values={9000:self.n,563:self.b,1126:2*self.b,1127:2*self.b+1,18000:2*self.n}
        if type(node.value)==int and node.value in values:return ast.copy_location(ast.Constant(values[node.value]),node)
        if isinstance(node.value,str):return ast.copy_location(ast.Constant(node.value.replace('/1126','/'+str(2*self.b))),node)
        return node

def bind(key,train_csv,model_dir,output):
    q=copy.deepcopy(entries()[key]);q.setdefault('condition',q.get('method',q['parameters'].get('arm')));q.setdefault('seed',q['parameters']['seed']);
    if q['condition'] not in ['random','lexical','original_random','vanilla','sbcl','uniform','adaptive30','adaptive50','dynamic_uniform','mixed_random_only','mixed_hard_only']:raise ValueError('Dose/legacy conditions use the preserved phase4 training script; see docs/REPRODUCTION.md')
    cfg=q['parameters'];c,t=modules();n=15000 if q['cohort'] in ['Phase6A_CLINC150','Phase7B_CLINC_MPNet'] else 9000
    c.TRAIN_CSV=Path(train_csv).resolve();c.MODEL_DIR=Path(model_dir).resolve();c.MODEL_REV=cfg['model_revision'];c.ARTIFACT_PROPOSAL=ROOT/'datasets';c.ROOT=ORIGINAL/'Experiment_Workspace/experiment'
    c.EXPECTED_SHA=cfg['train_sha256']
    if sha(c.TRAIN_CSV)!=c.EXPECTED_SHA:raise ValueError('Training CSV differs from original data')
    rows=c.load_csv(c.TRAIN_CSV);index,valid=(list(range(n)),[]) if n==15000 else c.pilot.split_rows(rows)
    assert len(index)==n
    def model(device):
        from transformers import AutoModel,AutoTokenizer
        for name,h in cfg['model_assets'].items():
            if sha(c.MODEL_DIR/name)!=h:raise ValueError('Pretrained asset hash differs: '+name)
        tokenizer=AutoTokenizer.from_pretrained(c.MODEL_DIR,local_files_only=True)
        return AutoModel.from_pretrained(c.MODEL_DIR,local_files_only=True,use_safetensors=True).to(device),tokenizer
    c.load_base_model=model
    p=types.SimpleNamespace(C=c,T=t,OUT=Path(output).resolve(),now=lambda:datetime.now(timezone.utc).isoformat(),data=lambda:(rows,index,valid))
    work=ORIGINAL/'Experiment_Workspace'
    # Integrity module is loaded in isolation and bound to the portable paths.
    original=sys.modules.get('common');sys.modules['common']=c
    try:
        spec=importlib.util.spec_from_file_location('sbcl_runtime_integrity',work/'experiment/integrity.py');i=importlib.util.module_from_spec(spec);spec.loader.exec_module(i)
    finally:
        if original is None:sys.modules.pop('common',None)
        else:sys.modules['common']=original
    p.I=i;p.save=i.atomic_json
    i.source_hashes=lambda:{str(f.relative_to(ROOT)):sha(f) for folder in [ROOT/'src',ROOT/'reproduction'] for f in sorted(folder.rglob('*.py'))}
    select(work/'experiment/integrity.py',['validate_training'],i.__dict__,Budget(n))
    def state_digest(state):
        h=hashlib.sha256()
        for k,v in sorted(state.items()):h.update(k.encode());h.update(str(v.dtype).encode());h.update(v.detach().contiguous().cpu().numpy().tobytes())
        return h.hexdigest()
    p.state_digest=state_digest
    ns=losses(p);condition=q['condition'];base_online=ns['Online']
    if condition in ['adaptive30','adaptive50','dynamic_uniform']:
        p.REF=json.loads((ROOT/'data/calibration_full_precision.json').read_text())['Banking77 + MiniLM']['weights']['sbcl'];p.BaseOnline=base_online
        ns=select(ORIGINAL/'Phase6B_Adaptive/src/adaptive.py',['log_weights','weighted_loss','Online'],dict(P=p,torch=torch,math=math,np=np,LOG_EDGES=np.arange(-16.,49.,1.)))
        select(work/'phase5/losses.py',['forward_loss'],ns)
    elif condition in ['mixed_random_only','mixed_hard_only']:
        ns=select(ORIGINAL/'Phase7_SourceAblation/src/experiment.py',['logs','weighted_loss','Online'],dict(P=p,C=c,BaseOnline=base_online,torch=torch,math=math,np=np))
        select(work/'phase5/losses.py',['forward_loss'],ns)
    else:
        ns.update(C=c,_Online=base_online,BATCHES=math.ceil(n/16),__name__=__name__)
        select(ORIGINAL/'Phase6A_CLINC150/src/adapter.py',['Online'],ns)
        ns['Online'].active_h=0 if condition in ['random','original_random','hard0_shared','hard0'] else 4 if condition in ['lexical','hard100_shared','hard100_legacy'] else 2
        # This is the existing pure-source diagnostic adapter; optimization is unchanged.
    online=ns['Online']
    # Online.finish's epoch divisor follows the already-used CLINC budget transform.
    if n==15000:
        old_finish=online.finish
        def finish(self,update,loss):
            r=old_finish(self,update,loss);r['epoch']=(update-1)//math.ceil(n/16)+1;return r
        online.finish=finish
    env=dict(P=p,Counter=Counter,defaultdict=defaultdict,gc=gc,time=time,np=np,torch=torch,pd=pd,Online=online,forward_loss=ns['forward_loss'])
    select(work/'phase5/training.py',['groups','train'],env,Budget(n))
    ti=json.loads((ROOT/'configs/tuple_index.json').read_text())[key];tuple_path=ROOT/ti['path'];assert sha(tuple_path)==ti['sha256']
    cfg.update(tuple_file=str(tuple_path),tuple_file_sha256=ti['sha256'],expected_updates=2*math.ceil(n/16))
    if 'loss_config' not in cfg:cfg['loss_config']={'weights':[1.,1.]}
    if 'initial_model_state_sha256' not in cfg:
        cal=json.loads((ROOT/'data/calibration_full_precision.json').read_text())
        setting=('CLINC150' if n==15000 else 'Banking77')+' + '+('MPNet' if 'MPNet' in str(q['cohort']) else 'MiniLM')
        cfg['initial_model_state_sha256']=json.loads((ROOT/'configs/initial_state_hashes.json').read_text())[setting]
    cfg['release_binding']={'original_run_key':key,'original_config_fingerprint':q.get('config_fingerprint'),'tuple_content_sha256':ti.get('content_sha256'),'optimization_functions':'preserved phase5 engine; existing CLINC budget transform'}
    entry=dict(q,config=cfg)
    return p,entry,env['train']

def main():
    ap=argparse.ArgumentParser(description='Reuse preserved research engine with supplied external assets')
    ap.add_argument('--list',action='store_true');ap.add_argument('--run-key');ap.add_argument('--train-csv');ap.add_argument('--model-dir');ap.add_argument('--output',default='outputs/reproduction');ap.add_argument('--allow-training',action='store_true');a=ap.parse_args()
    if a.list:
        ti=json.loads((ROOT/'configs/tuple_index.json').read_text());print('\n'.join(ti));return
    if not a.allow_training:ap.error('Training is opt-in: --allow-training required')
    if not all([a.run_key,a.train_csv,a.model_dir]):ap.error('--run-key, --train-csv and --model-dir required')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Original protocol requires CUDA BF16')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        _,entry,train=bind(a.run_key,a.train_csv,a.model_dir,a.output);train(entry)
