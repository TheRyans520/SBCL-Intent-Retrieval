"""Banking77 validation-only namespace; audited Phase5 engine reused unchanged."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter,defaultdict
import ast,gc,hashlib,importlib.util,math,os,sys,time
import numpy as np
import pandas as pd
import torch
CODE=Path(__file__).resolve().parent;OUT=CODE.parent;ROOT=OUT.parent;WORK=ROOT/'Experiment_Workspace'
sys.path.insert(0,str(WORK/'phase5'))
import phase5_shared as Base
C=Base.C;T=Base.T;OldI=Base.I;SEEDS=Base.SEEDS
spec=importlib.util.spec_from_file_location('integrity6b',WORK/'experiment/integrity.py');I=importlib.util.module_from_spec(spec);spec.loader.exec_module(I)
REF=Base.read(Base.OUT/'calibration.json')['weights']['sbcl']
CONDITIONS={'adaptive30':{'label':'Adaptive SBCL-30','h':2,'rho':.3},'adaptive50':{'label':'Adaptive SBCL-50','h':2,'rho':.5},'dynamic_uniform':{'label':'Dynamic Uniform','h':2,'rho':None}}
LABELS={k:v['label'] for k,v in CONDITIONS.items()};LABELS.update(fixed='Fixed SBCL',vanilla='Vanilla Mixed',original_random='Original Random',restricted_random='Restricted Random',hard25='Hard25')
def boundary(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        p=Path(os.fsdecode(args[0])).resolve()
        if ROOT/'Phase6_Evaluation' in p.parents or ROOT/'Phase6A_CLINC150' in p.parents:raise PermissionError('Phase6B prohibits historical test-result workspaces')
        if p.name=='test.csv' or any(x in p.name for x in ['predictions_test','test_embeddings','test_order']):raise PermissionError('Phase6B prohibits official test data/results')
sys.addaudithook(boundary)
def now():return datetime.now(timezone.utc).isoformat()
def save(p,x):I.atomic_json(p,x)
def read(p):return C.load_json(p)
def data():return Base.data()
def state_digest(state):return Base.state_digest(state)
def arrays_digest(a):return Base.arrays_digest(a)
def table(name,x):
    f=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x);I.atomic_write(OUT/'tables'/name,lambda p:f.to_csv(p,index=False));return f
def reuse(path,names,namespace,rename=False):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'));nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names];assert {n.name for n in nodes}==set(names)
    tree=ast.Module(body=nodes,type_ignores=[])
    if rename:
        class Rename(ast.NodeTransformer):
            def visit_Constant(self,n):return ast.copy_location(ast.Constant(n.value.replace('phase5_config_fingerprint','phase6b_config_fingerprint')),n) if isinstance(n.value,str) else n
        tree=Rename().visit(tree)
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),namespace);return namespace
CORE=[CODE/n for n in ['adapter.py','adaptive.py','runner.py','register.py']]+[WORK/'phase5'/n for n in ['phase5_shared.py','training.py','losses.py']]+list((WORK/'experiment').glob('*.py'))
def core_hashes():return {p.relative_to(ROOT).as_posix():I.sha256(p) for p in sorted(CORE)}
I.source_hashes=core_hashes
_olns={'P':sys.modules[__name__],'torch':torch,'math':math};reuse(WORK/'phase5/losses.py',['Online'],_olns);BaseOnline=_olns['Online']
from adaptive import Online,weighted_loss
_forward={'P':sys.modules[__name__],'torch':torch,'weighted_loss':weighted_loss};reuse(WORK/'phase5/losses.py',['forward_loss'],_forward);forward_loss=_forward['forward_loss']
_engine={'P':sys.modules[__name__],'Counter':Counter,'defaultdict':defaultdict,'gc':gc,'time':time,'np':np,'torch':torch,'pd':pd,'Online':Online,'forward_loss':forward_loss};reuse(WORK/'phase5/training.py',['groups','train'],_engine);train=_engine['train']
def registry():
    r=read(OUT/'EXPERIMENT_REGISTRY.json');lock=read(OUT/'protocol_lock.json')
    for n,h in lock['definitions'].items():assert I.sha256(OUT/n)==h,f'Frozen file changed:{n}'
    assert core_hashes()==lock['core_source_hashes'];Base.registry();return r
def validate(directory,config):
    m=I.validate_training(directory,config);f=pd.read_csv(Path(directory)/'online_metrics.csv')
    assert I.sha256(Path(directory)/'online_metrics.csv')==m['artifacts']['online_metrics.csv']
    assert len(f)==1126 and f.anchors.sum()==18000 and np.isfinite(f.select_dtypes('number')).all().all()
    assert f.target_deviation_max_abs.max()<3e-6 and f.log_partition_error_max_abs.max()<5e-6 and f.reference_negative_mass_error_max_abs.max()<3e-6
    return m

