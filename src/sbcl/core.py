"""Load existing research definitions without executing historical orchestration."""
from pathlib import Path
import ast,hashlib,json,types
ROOT=Path(__file__).resolve().parents[2]
ORIGINAL=ROOT/'reproduction'
def select(path,names,namespace,transform=None):
    path=Path(path);tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise ValueError(f'Missing definitions in {path.name}')
    tree=ast.Module(body=nodes,type_ignores=[])
    if transform:tree=transform.visit(tree)
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),namespace)
    return namespace

def modules():
    import numpy as np
    import torch,math,random,csv,sys
    work=ORIGINAL/'Experiment_Workspace';ns=dict(np=np,torch=torch,math=math,random=random,csv=csv,sys=sys,Path=Path,hashlib=hashlib,json=json)
    c=types.SimpleNamespace(TAU=.05,MAXLEN=64,LR=2e-5,EPOCHS=2,EFF_BATCH=16,MICRO=4,SEEDS=[13,29,43,71,101],ARM_CODE={'random':0,'lexical':1,'mixed':2})
    pilot=select(work/'pilot/lexical.py',['normalize','features','split_rows','build_scorer'],dict(ns,defaultdict=__import__('collections').defaultdict,Counter=__import__('collections').Counter,re=__import__('re')))
    c.pilot=types.SimpleNamespace(**{k:pilot[k] for k in ['normalize','features','split_rows','build_scorer']})
    names=['load_csv','rng_anchor','rng_positive','rng_negative','rank_scores','encode_texts']
    common=select(work/'experiment/common.py',names,dict(ns,ARM_CODE=c.ARM_CODE,MAXLEN=c.MAXLEN))
    for n in names:setattr(c,n,common[n])
    train=select(work/'experiment/train.py',['draw_uniform','draw_negatives','build_epoch_tuples','microbatch_texts','accumulated_step'],dict(ns,C=c,Counter=__import__('collections').Counter,defaultdict=__import__('collections').defaultdict))
    return c,types.SimpleNamespace(**{k:train[k] for k in ['draw_uniform','draw_negatives','build_epoch_tuples','microbatch_texts','accumulated_step']})

def losses(p):
    import torch,math
    path=ORIGINAL/'Experiment_Workspace/phase5/losses.py'
    return select(path,['weighted_loss','Online','forward_loss'],{'P':p,'torch':torch,'math':math})

def calibration():
    import numpy as np
    from scipy.special import softmax
    from scipy.optimize import brentq
    return select(ORIGINAL/'Experiment_Workspace/phase5/calibration.py',['probabilities','measures','solve'],dict(np=np,softmax=softmax,brentq=brentq))

def registry():return json.loads((ROOT/'protocols/training_configurations.json').read_text(encoding='utf-8'))
def entries():return {str(q['cohort'])+'/'+q['run_id']:q for q in registry()['runs']}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
