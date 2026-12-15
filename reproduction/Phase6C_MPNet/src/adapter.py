"""MPNet-specific namespace; immutable Banking77 tuples and audited kernels reused."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter,defaultdict
import ast,gc,hashlib,importlib.util,math,sys,time
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from scipy.special import softmax
CODE=Path(__file__).resolve().parent;OUT=CODE.parent;ROOT=OUT.parent;WORK=ROOT/'Experiment_Workspace'
sys.path.insert(0,str(WORK/'experiment'))
import common as OriginalC
import integrity as OldI
import train as T
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
C=module('common_mpnet',WORK/'experiment/common.py');I=module('integrity_mpnet',WORK/'experiment/integrity.py');I.C=C
PLAN=C.load_json(OUT/'storage_plan.json');PROV=C.load_json(OUT/'MODEL_PROVENANCE.json');RUNS=Path(PLAN['run_directory']);ASSETS=Path(PLAN['artifact_root']);DIM=768
C.MODEL_DIR=Path(PLAN['model_directory']);C.MODEL_REV=PROV['revision'];C.RUNS=RUNS
SEEDS=C.SEEDS;METHODS=['random','lexical','vanilla','uniform','sbcl'];LABELS={'random':'Original Random','lexical':'Lexical Hard','vanilla':'Vanilla Mixed','uniform':'Uniform Attenuation','sbcl':'Fixed SBCL','frozen':'Frozen MPNet'}
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return C.load_json(p)
def save(p,x):I.atomic_json(p,x)
def table(name,x):
    f=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x);I.atomic_write(OUT/'tables'/name,lambda p:f.to_csv(p,index=False));return f
def data():
    rows=C.load_train();index,valid=C.get_split(rows);assert len(index)==9000 and len(valid)==1003;return rows,index,valid
def arrays_digest(a):return hashlib.sha256(np.asarray(a,dtype='<i4').tobytes()).hexdigest()
def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(str(v.dtype).encode());h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
class Adapt(ast.NodeTransformer):
    def __init__(self,dimension=False,runpath=False,identity=False):self.dimension=dimension;self.runpath=runpath;self.identity=identity
    def visit_Constant(self,n):
        if self.dimension and type(n.value)==int and n.value==384:return ast.copy_location(ast.Constant(DIM),n)
        if self.identity and isinstance(n.value,str):return ast.copy_location(ast.Constant(n.value.replace('phase5_config_fingerprint','phase6c_config_fingerprint')),n)
        return n
    def visit_BinOp(self,n):
        n=self.generic_visit(n)
        if self.runpath and isinstance(n.op,ast.Div) and isinstance(n.left,ast.Attribute) and isinstance(n.left.value,ast.Name) and n.left.value.id=='P' and n.left.attr=='OUT' and isinstance(n.right,ast.Constant) and n.right.value=='runs':return ast.copy_location(ast.Attribute(value=ast.Name(id='P',ctx=ast.Load()),attr='RUNS',ctx=ast.Load()),n)
        return n
def reuse(path,names,namespace,**adapt):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'));nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names];assert {n.name for n in nodes}==set(names)
    tree=Adapt(**adapt).visit(ast.Module(body=nodes,type_ignores=[]));exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),namespace);return namespace
CORE=[CODE/n for n in ['adapter.py','prepare.py','runner.py']]+[WORK/'phase5'/n for n in ['training.py','losses.py','calibration.py']]+list((WORK/'experiment').glob('*.py'))
def core_hashes():return {p.relative_to(ROOT).as_posix():I.sha256(p) for p in sorted(CORE)}
I.source_hashes=core_hashes;reuse(WORK/'experiment/integrity.py',['load_embeddings'],I.__dict__,dimension=True)
_identity=I.embedding_identity
def embedding_identity(checkpoint,ids,split='index'):
    d=_identity(checkpoint,ids,split);d.update(encoder='sentence-transformers/all-mpnet-base-v2',embedding_dim=DIM);return d
I.embedding_identity=embedding_identity
_loss={'P':sys.modules[__name__],'torch':torch,'math':math};reuse(WORK/'phase5/losses.py',['weighted_loss','Online','forward_loss'],_loss);weighted_loss=_loss['weighted_loss'];BaseOnline=_loss['Online'];forward_loss=_loss['forward_loss']
class Online(BaseOnline):
    active_h=2
    @torch.no_grad()
    def add(self,logits,cosines):
        if self.active_h==2:return super().add(logits,cosines)
        z=logits.detach().float();cos=cosines.detach().float();p=z.softmax(1);neg=p[:,1:].sum(1);zero=torch.zeros_like(neg);mx=p[:,1:].max(1).values;hard=self.active_h==4;rand=self.active_h==0
        v=[p[:,0],neg,neg if hard else zero,neg if rand else zero,torch.ones_like(neg) if hard else zero,cos[:,1:].mean(1) if hard else zero,cos[:,1:].mean(1) if rand else zero,cos[:,1:].max(1).values if hard else zero,cos[:,1:].max(1).values if rand else zero,mx,mx if hard else zero,mx if rand else zero,mx/neg,p[:,0]-1.,neg/C.TAU if hard else zero,neg/C.TAU if rand else zero]
        self.parts.append(torch.stack([x.sum() for x in v]).detach());self.n+=len(z)
_engine={'P':sys.modules[__name__],'Counter':Counter,'defaultdict':defaultdict,'gc':gc,'time':time,'np':np,'torch':torch,'pd':pd,'Online':Online,'forward_loss':forward_loss};reuse(WORK/'phase5/training.py',['groups','train'],_engine,runpath=True);train=_engine['train']
_cal={'np':np,'softmax':softmax,'brentq':brentq};reuse(WORK/'phase5/calibration.py',['probabilities','measures','solve'],_cal);solve=_cal['solve'];measures=_cal['measures']
def source_registry(phase):
    d=ROOT/f'Phase{phase}_Experiments';r=read(d/'EXPERIMENT_REGISTRY.json');lock=read(d/'protocol_lock.json');assert I.sha256(d/'EXPERIMENT_REGISTRY.json')==lock['registry_sha256'];assert I.sha256(d/'EXPERIMENT_PROTOCOL.md')==lock['protocol_sha256'];return r
def tuple_source(seed,method):
    if method in ['vanilla','uniform','sbcl']:
        e=next(e for e in source_registry(5)['runs'] if e['condition']=='vanilla' and e['seed']==seed)
    else:e=next(e for e in source_registry(4)['runs'] if e['condition']=={'random':'original_random','lexical':'hard100_shared'}[method] and e['seed']==seed)
    path=Path(e['config']['tuple_file']);assert I.sha256(path)==e['config']['tuple_file_sha256'];a=np.load(path,allow_pickle=False)['tuples'];assert a.shape==(2,9000,6) and arrays_digest(a)==e['tuple_content_sha256'];return e,path,a
def registry():
    r=read(OUT/'EXPERIMENT_REGISTRY.json');lock=read(OUT/'protocol_lock.json')
    for n,h in lock['definitions'].items():assert I.sha256(OUT/n)==h,f'Frozen file changed:{n}'
    assert core_hashes()==lock['core_source_hashes'];assert I.sha256(C.MODEL_DIR/'model.safetensors')==PROV['weight_remote_lfs_sha256'];return r
def validate(e):
    d=RUNS/e['run_id'];m=I.validate_training(d,e['config']);f=pd.read_csv(d/'online_metrics.csv');assert I.sha256(d/'online_metrics.csv')==m['artifacts']['online_metrics.csv'];assert len(f)==1126 and f.anchors.sum()==18000 and np.isfinite(f.select_dtypes('number')).all().all();return m
def no_evaluation_guard():
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            p=Path(__import__('os').fsdecode(args[0])).resolve()
            if p.name=='test.csv' or 'predictions_test' in p.name or 'test_embeddings' in p.name or ROOT/'Phase6_Evaluation' in p.parents or ROOT/'Phase6A_CLINC150' in p.parents:raise PermissionError('Training/calibration cannot access official test data or outcomes')
    sys.addaudithook(guard)
