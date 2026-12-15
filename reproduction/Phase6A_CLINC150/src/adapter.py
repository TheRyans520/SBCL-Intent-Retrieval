"""Dataset/budget adapter around immutable audited functions; no Banking77 writes."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter,defaultdict
import ast,gc,hashlib,math,sys,time,types
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.optimize import brentq
from scipy.special import softmax
CODE=Path(__file__).resolve().parent;OUT=CODE.parent;ROOT=OUT.parent;WORK=ROOT/'Experiment_Workspace'
sys.path.insert(0,str(WORK/'experiment'))
import common as C
import integrity as I
import train as T
N=15000;BATCHES=math.ceil(N/16);UPDATES=2*BATCHES
SEEDS=C.SEEDS;METHODS=['random','lexical','vanilla','uniform','sbcl']
LABELS={'random':'Random','lexical':'Lexical Hard','vanilla':'Vanilla Mixed','uniform':'Uniform Attenuation','sbcl':'SBCL','frozen':'Frozen MiniLM','tfidf':'TF-IDF'}
C.DATA=OUT/'data';C.TRAIN_CSV=C.DATA/'train.csv';C.TEST_CSV=C.DATA/'test.csv';C.CACHE=OUT/'cache';C.RUNS=OUT/'runs'
if (OUT/'dataset_integrity.json').exists():C.EXPECTED_SHA=C.load_json(OUT/'dataset_integrity.json')['sha256']['train.csv']
elif C.TRAIN_CSV.exists():C.EXPECTED_SHA=I.sha256(C.TRAIN_CSV)
C.get_split=lambda rows:(list(range(N)),[])

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return C.load_json(p)
def save(p,x):I.atomic_json(p,x)
def table(name,x):
    f=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x);I.atomic_write(OUT/name,lambda p:f.to_csv(p,index=False));return f
def data():
    rows=C.load_train();assert len(rows)==N;return rows,list(range(N)),[]
def arrays_digest(a):return hashlib.sha256(np.asarray(a,dtype='<i4').tobytes()).hexdigest()
def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(str(v.dtype).encode());h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()

class Budget(ast.NodeTransformer):
    def visit_Constant(self,node):
        values={9000:N,563:BATCHES,1126:UPDATES,1127:UPDATES+1,18000:2*N}
        if type(node.value)==int and node.value in values:return ast.copy_location(ast.Constant(values[node.value]),node)
        if isinstance(node.value,str):return ast.copy_location(ast.Constant(node.value.replace('/1126','/'+str(UPDATES))),node)
        return node

def reuse(path,names,namespace,budget=False):
    """Select inspected definitions; imports/CLI/audit hooks never executed."""
    tree=ast.parse(Path(path).read_text(encoding='utf-8'));nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    tree=ast.Module(body=nodes,type_ignores=[])
    if budget:tree=Budget().visit(tree)
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),namespace)
    return namespace

CORE=[CODE/'adapter.py',CODE/'prepare.py',CODE/'runner.py',WORK/'experiment/common.py',WORK/'experiment/integrity.py',WORK/'experiment/train.py',WORK/'pilot/lexical.py',WORK/'phase5/losses.py',WORK/'phase5/training.py',WORK/'phase5/calibration.py',WORK/'phase6/panels.py',WORK/'phase6/evaluate.py',WORK/'phase6/inference6.py']
def core_hashes():return {p.relative_to(ROOT).as_posix():I.sha256(p) for p in CORE}
I.source_hashes=core_hashes
reuse(WORK/'experiment/integrity.py',['protocol','validate_training'],I.__dict__,budget=True)
_validate=I.validate_training
def validate_training(directory,config=None):
    m=_validate(directory,config);d=Path(directory);f=pd.read_csv(d/'online_metrics.csv')
    assert I.sha256(d/'online_metrics.csv')==m['artifacts']['online_metrics.csv']
    assert len(f)==UPDATES and f.anchors.sum()==2*N and f['update'].tolist()==list(range(1,UPDATES+1))
    assert f.epoch.tolist()==[1]*BATCHES+[2]*BATCHES and np.isfinite(f.select_dtypes('number')).all().all()
    return m
I.validate_training=validate_training

_lossns={'P':sys.modules[__name__],'torch':torch,'math':math}
reuse(WORK/'phase5/losses.py',['weighted_loss','Online','forward_loss'],_lossns)
weighted_loss=_lossns['weighted_loss'];forward_loss=_lossns['forward_loss'];_Online=_lossns['Online']
class Online(_Online):
    """Exact mixed instrumentation; source masks generalized only for pure-source arms."""
    active_h=2
    @torch.no_grad()
    def add(self,logits,cosines):
        if self.active_h==2:return super().add(logits,cosines)
        z=logits.detach().float();cos=cosines.detach().float();p=z.softmax(1);neg=p[:,1:].sum(1);zero=torch.zeros_like(neg)
        hard=neg if self.active_h==4 else zero;rand=neg if self.active_h==0 else zero
        hc=cos[:,1:].mean(1) if self.active_h==4 else zero;rc=cos[:,1:].mean(1) if self.active_h==0 else zero
        hm=cos[:,1:].max(1).values if self.active_h==4 else zero;rm=cos[:,1:].max(1).values if self.active_h==0 else zero
        mx=p[:,1:].max(1).values
        values=[p[:,0],neg,hard,rand,hard/neg,hc,rc,hm,rm,mx,mx if self.active_h==4 else zero,mx if self.active_h==0 else zero,mx/neg,p[:,0]-1.,hard/C.TAU,rand/C.TAU]
        self.parts.append(torch.stack([x.sum() for x in values]).detach());self.n+=len(z)
    def finish(self,update,loss):
        r=super().finish(update,loss);r['epoch']=(update-1)//BATCHES+1;return r

_trainns={'P':sys.modules[__name__],'Counter':Counter,'defaultdict':defaultdict,'gc':gc,'time':time,'np':np,'torch':torch,'pd':pd,'Online':Online,'forward_loss':forward_loss}
reuse(WORK/'phase5/training.py',['groups','train'],_trainns,budget=True)
train=_trainns['train']
_calns={'np':np,'softmax':softmax,'brentq':brentq}
reuse(WORK/'phase5/calibration.py',['probabilities','measures','solve'],_calns)
solve=_calns['solve'];measures=_calns['measures']
_panelns={'P':sys.modules[__name__],'np':np,'Counter':Counter,'math':math,'sparse':sparse,'random':__import__('random')}
reuse(WORK/'phase6/panels.py',['fitted_lexical','query_vector','construct'],_panelns)
fitted_lexical=_panelns['fitted_lexical'];query_vector=_panelns['query_vector'];construct=_panelns['construct']
_statsns={'np':np}
reuse(WORK/'phase6/inference6.py',['paired','holm'],_statsns)
paired=_statsns['paired'];holm=_statsns['holm']

def registry():
    r=read(OUT/'EXPERIMENT_REGISTRY.json');lock=read(OUT/'protocol_lock.json')
    for n,h in lock['definitions'].items():assert I.sha256(OUT/n)==h,f'Frozen definition changed:{n}'
    assert core_hashes()==lock['core_source_hashes']
    assert I.sha256(C.TRAIN_CSV)==r['runs'][0]['config']['train_sha256']==C.EXPECTED_SHA
    return r
def training_guard():
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            p=Path(__import__('os').fsdecode(args[0])).resolve()
            if p.parent==C.DATA and p.name in ['val.csv','test.csv','data_full.json']:raise PermissionError('Training/calibration cannot read validation/test data')
    sys.addaudithook(guard)
