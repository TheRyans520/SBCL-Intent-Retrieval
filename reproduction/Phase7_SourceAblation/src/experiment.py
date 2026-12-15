"""Post-presentation source-removal experiment. Only new namespace writes."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
import argparse, ast, copy, gc, hashlib, json, math, os, shutil, sys, time, traceback, types
import numpy as np
import pandas as pd
_runtime=Path(__file__).resolve().parent.parent/'local/runtime'
_runtime.mkdir(parents=True,exist_ok=True)
os.environ['TMP']=os.environ['TEMP']=str(_runtime)
os.environ['TORCHINDUCTOR_CACHE_DIR']=str(_runtime/'torch_inductor')
os.environ['MPLCONFIGDIR']=str(_runtime/'matplotlib')
import torch
from scipy.optimize import brentq
from scipy.special import softmax
from threadpoolctl import threadpool_limits
CODE=Path(__file__).resolve().parent; OUT=CODE.parent; ROOT=OUT.parent; WORK=ROOT/'Experiment_Workspace'
sys.path.insert(0,str(WORK/'experiment'))
import common as C
import integrity as I
import train as T
from retrieval_metrics import metrics, aligned_predictions
from stats import paired_stats
SEEDS=[13,29,43,71,101]; METHODS=['mixed_random_only','mixed_hard_only']; N=9000; UPDATES=1126
P=sys.modules[__name__]
CORE=[Path(__file__),WORK/'phase5/training.py',WORK/'phase5/losses.py',WORK/'phase5/evaluation.py',WORK/'phase6/evaluate.py',WORK/'phase6/shared6.py',WORK/'experiment/stats.py']+list((WORK/'experiment').glob('*.py'))
def now(): return datetime.now(timezone.utc).isoformat()
def read(p): return C.load_json(p)
def save(p,x): I.atomic_json(p,x)
def core_hashes(): return {p.relative_to(ROOT).as_posix():I.sha256(p) for p in sorted(set(CORE))}
I.source_hashes=core_hashes
# A process-level write guard protects every completed phase and environment.
_ALLOWED=[OUT.resolve()]
def boundary(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        p=Path(os.fsdecode(args[0])).resolve(); mode=args[1]; flags=args[2] if len(args)>2 else 0
        write=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if write and not any(p==r or r in p.parents for r in _ALLOWED): raise PermissionError('New experiment write boundary: '+str(p))
        if TRAIN_GUARD and (p.name=='test.csv' or 'predictions_test' in p.name or 'test_embeddings' in p.name or (ROOT/'Phase6_Evaluation' in p.parents and p.name!='EXPERIMENT_REGISTRY.json')): raise PermissionError('Training cannot read test data/outcomes')
TRAIN_GUARD=False
sys.addaudithook(boundary)
def reuse(path,names,ns):
    tree=ast.parse(Path(path).read_text(encoding='utf8')); nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),ns); return ns

def data():
    rows=C.load_train(); index,valid=C.get_split(rows); assert len(index)==N and len(valid)==1003
    return rows,index,valid
train_data=data

def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()): h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def array_digest(a): return hashlib.sha256(np.asarray(a,dtype='<i4').tobytes()).hexdigest()
def logs(weights):
    wh,wr=map(float,weights)
    if not all(math.isfinite(w) and w>=0 for w in (wh,wr)) or wh+wr<=0: raise ValueError('Need nonnegative finite source weights and one active source')
    return [0.,math.log(wh) if wh else -math.inf,math.log(wh) if wh else -math.inf,math.log(wr) if wr else -math.inf,math.log(wr) if wr else -math.inf]
def weighted_loss(logits,weights=(1.,1.)):
    lw=logs(weights)
    if tuple(weights)==(1.,1.): return torch.nn.functional.cross_entropy(logits,torch.zeros(len(logits),dtype=torch.long,device=logits.device))
    z=logits.to(torch.float64 if logits.dtype==torch.float64 else torch.float32)
    return (torch.logsumexp(z+z.new_tensor(lw),dim=1)-z[:,0]).mean()
_loss={'P':P,'torch':torch,'math':math}; reuse(WORK/'phase5/losses.py',['Online','forward_loss'],_loss); BaseOnline=_loss['Online']
class Online(BaseOnline):
    @torch.no_grad()
    def add(self,logits,cosines):
        z=logits.detach().float(); cos=cosines.detach().float(); p=(z+z.new_tensor(logs(self.weights))).softmax(1)
        h=p[:,1:3].sum(1);r=p[:,3:5].sum(1);n=h+r
        v=[p[:,0],n,h,r,h/n,cos[:,1:3].mean(1),cos[:,3:5].mean(1),cos[:,1:3].max(1).values,cos[:,3:5].max(1).values,p[:,1:].max(1).values,p[:,1:3].max(1).values,p[:,3:].max(1).values,p[:,1:].max(1).values/n,p[:,0]-1.,h/C.TAU,r/C.TAU]
        self.parts.append(torch.stack([x.sum() for x in v]).detach());self.n+=len(z)
_loss['weighted_loss']=weighted_loss; forward_loss=_loss['forward_loss']
_engine={'P':P,'Counter':Counter,'defaultdict':defaultdict,'gc':gc,'time':time,'np':np,'torch':torch,'pd':pd,'Online':Online,'forward_loss':forward_loss}
reuse(WORK/'phase5/training.py',['groups','train'],_engine); train=_engine['train']
_vm={'P':P,'np':np,'pd':pd,'torch':torch,'time':time,'json':json,'Path':Path,'metrics':metrics,'aligned_predictions':aligned_predictions,'__file__':str(WORK/'phase5/evaluation.py')}
reuse(WORK/'phase5/evaluation.py',['evaluate'],_vm)
_shared={'np':np};reuse(WORK/'phase6/shared6.py',['signal','describe'],_shared);signal=_shared['signal'];describe=_shared['describe']
_pop={'P':P};reuse(WORK/'phase6/evaluate.py',['population_metrics'],_pop); population_metrics=_pop['population_metrics']
_tm={'P':P,'np':np,'pd':pd,'torch':torch,'time':time,'json':json,'Path':Path,'gc':gc,'population_metrics':population_metrics,'__file__':str(WORK/'phase6/evaluate.py')};reuse(WORK/'phase6/evaluate.py',['evaluate'],_tm)
PROTOCOL='''# Phase7: post-presentation source-removal ablation
Authority: user instruction on 2026-12-14 to improve experiments before report, accepting two source-removal conditions. This supersedes prior stop instruction only for this independent follow-up. No report/PPT edits, adaptive optimization, search or alteration of 125 frozen fits.

## Question and conditions
Does Fixed SBCL benefit from retaining lexical negatives relative to dropping that source? Two new conditions, mixed_random_only and mixed_hard_only, seeds13/29/43/71/101 (10 full fits). EXACT Phase5 Mixed tuple files, full six-text forward (anchor,positive,2hard,2random), shared initial model and Torch seed s. Inactive source has zero loss weight, two active negatives. This is an endpoint source-removal intervention, NOT four-negative Original Random/Lexical and not a four-active-negative comparison. Unused texts are still encoded to preserve padding/dropout layout. Sampling records count all four slots; active objective count is separately2. No new tuple draws.

## Calibration before outcomes
Reuse SHA-verified Frozen MiniLM training-only logits (90000 tuples, 5 seeds x2epochs); verify corresponding source tuple/Frozen hashes. Target exact historical Fixed initial mean total negative probability .21591793515321447. For each retained source solve one scalar positive weight in log domain[-40,40] so mean total negative probability matches target including positive denominator; inactive source logweight=-inf, exactly zero derivative wrt inactive logits. Residual<1e-10. No validation/test in calibration. Matching is pooled initialization only, not per tuple, gradient norm or trajectory. Weights fixed and shared across seeds.

## Fixed original training
MiniLM revision/tokenizer/weights identical toPhase5, mask-mean/L2, maxlen64,tau.05,AdamW2e-5,betas(.9,.999),wd.01,eps1e-8,2epochs1126updates,effective16,micro4,BF16train/FP32eval,finalepoch only. Same anchor/positive/sourceorder/init/Torch seed asPhase5. Explicit positive weight1,no inbatch, no early stopping. Common unweighted4-negative panels ALWAYS used in diagnostics, including for endpoints. Native weighted training losses not comparable across objectives. Full actual-online diagnostics from optimized forward, no extra RNG calls.

## Outcomes and inference
Primary: official Banking77 duplicate-excluded3073 test Acc1. Secondary full3080; exploredvalidation1003,Acc3/5,MRR10,macrointent,fullindexmargin,commonrandom/hardpanel loss/margin,sourceprobabilities. ExistingPhase5 validation andPhase6 test controls reused with hashes, not newly refit. Freeze all10 final checkpoint hashes after validation before new test predictions. Benchmark already used; post-presentation exploratory extension, not untouched independent confirmation.
Two newly registered primary testAcc1 contrasts: C1=FixedSBCL minus MixedRandomOnly; C2=FixedSBCL minus MixedHardOnly. All5 paired effects;10000 sign/10000bootstrap,seed7607,1000sign then1000bootstrap x10,5 models kept together per query; unadjusted95%querypercentileCI,Holm2 within this new family only. Queryconditional,notseedpopulation. Validation and other metrics descriptive; no nonsignificance/equivalence claims. Fixed must outperform random-only to establish incremental benefit of retaining hard source in this setting; otherwise state benefit not established or adverse. Also show Uniform/Vanilla/Original/Restricted context without extra significance families. No outcome-selected configurations/subgroups.

## Gates and integrity
Mathematical zero-mask loss/gradient tests, positive-weight exact identity, tuple hashes/shape/eligibility, Frozen training calibration checks, CUDA BF16actualforward/backward smoke and pooling/384D/finite,source/environment/write boundary, disk capacity precede training. First full registered run benchmarks real throughput; keep it as one of10. Every completed model requires1126losses,18000anchors,finiteonline,atomicfinal/resume/config/source/environment identities, strictweights_only loading,hashcheckedvalidation/test. Preserve failedattempts and alloldartifacts. No fullrankingduplication. Human81-pair worksheet unchanged. Any further CLINCMPNet completion gets separate pre-outcome namespace/protocol and resource decision.
'''
def registry():
    r=read(OUT/'EXPERIMENT_REGISTRY.json'); lock=read(OUT/'protocol_lock.json')
    for n,h in lock['definitions'].items(): assert I.sha256(OUT/n)==h,'Frozen definition changed: '+n
    assert core_hashes()==lock['source_hashes'],'Frozen implementation changed'
    return r

def inspect():
    import zipfile,re
    p=ROOT/'presentation/Team52.pptx'
    if p.exists():
        with zipfile.ZipFile(p) as z:
            names=sorted([n for n in z.namelist() if __import__('re').fullmatch(r'ppt/slides/slide\d+\.xml',n)],key=lambda s:int(re.search(r'slide(\d+)',s).group(1)))
            slides=[]
            for n in names:
                import xml.etree.ElementTree as ET
                e=ET.fromstring(z.read(n));s=[t.text for t in e.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}t') if t.text];slides.append({'slide':n,'text':s})
        save(OUT/'PRESENTATION_TEXT_AUDIT.json',{'path':str(p),'sha256':I.sha256(p),'slides':slides});print(json.dumps(slides,ensure_ascii=True),flush=True)
    print('RESOURCE',json.dumps({'environment':I.environment(),'bf16':torch.cuda.is_bf16_supported(),'gpu':torch.cuda.get_device_properties(0).total_memory,'D_free':shutil.disk_usage(ROOT).free,'C_free':shutil.disk_usage('C:/').free}),flush=True)

def prepare():
    global TRAIN_GUARD
    TRAIN_GUARD=True
    if (OUT/'protocol_lock.json').exists(): registry(); print('ALREADY REGISTERED');return
    for n in ['runs','tables','logs','local','figures','attempts']: (OUT/n).mkdir(parents=True,exist_ok=True)
    old=read(ROOT/'Phase5_Experiments/EXPERIMENT_REGISTRY.json'); cal=read(ROOT/'Phase5_Experiments/calibration.json')
    oldlock=read(ROOT/'Phase5_Experiments/protocol_lock.json'); assert I.sha256(ROOT/'Phase5_Experiments/EXPERIMENT_REGISTRY.json')==oldlock['registry_sha256']
    zp=ROOT/'Phase5_Experiments/local/calibration_logits.npy'; assert I.sha256(zp)==cal['logits_sha256'];z=np.load(zp,allow_pickle=False);assert z.shape==(90000,5)
    fp=ROOT/'Phase2_Verification/embeddings/frozen/index_embeddings.npy';assert I.sha256(fp)==cal['frozen_index_sha256']
    target=cal['diagnostics']['sbcl']['negative_mass_mean'];weights={};diagnostics={}
    for method in METHODS:
        def measure(t):
            w=math.exp(t);ww=[0.,w] if method=='mixed_random_only' else [w,0.];p=softmax(z+np.array(logs(ww)),axis=1);return p[:,1:].sum(1).mean()
        t=brentq(lambda t:measure(t)-target,-40,40,xtol=1e-13,rtol=1e-14);w=math.exp(t);weights[method]=[0.,w] if method=='mixed_random_only' else [w,0.]
        diagnostics[method]={'mean_negative_mass':float(measure(t)),'residual':float(measure(t)-target)};assert abs(measure(t)-target)<1e-10
    result={'weights':weights,'diagnostics':diagnostics,'target':target,'tuples':90000,'source_calibration_sha256':I.sha256(ROOT/'Phase5_Experiments/calibration.json'),'source_logits_sha256':I.sha256(zp),'frozen_index_sha256':I.sha256(fp),'training_only':True,'created_utc':now()};save(OUT/'calibration.json',result)
    entries=[]
    for seed in SEEDS:
        e=next(e for e in old['runs'] if e['condition']=='sbcl' and e['seed']==seed);a=np.load(e['config']['tuple_file'],allow_pickle=False)['tuples'];assert a.shape==(2,N,6) and array_digest(a)==e['tuple_content_sha256'];assert I.sha256(e['config']['tuple_file'])==e['config']['tuple_file_sha256']
        for method in METHODS:
            cfg=copy.deepcopy(e['config']);cfg.update(arm=method,stage='postpresentation_source_removal',active_negatives=2,forward_negative_slots=4,loss_config={'formula':'zero_masked_explicit_InfoNCE','weights':weights[method],'positive_weight':1.},source_removal_core_hashes=core_hashes(),calibration_sha256=I.sha256(OUT/'calibration.json'))
            runid=f'P7_{method}_s{seed}';entries.append({'run_id':runid,'condition':method,'seed':seed,'config':cfg,'config_fingerprint':I.fingerprint(cfg),'tuple_content_sha256':e['tuple_content_sha256'],'paired_phase5_sbcl_run_id':e['run_id']})
    (OUT/'EXPERIMENT_PROTOCOL.md').write_text(PROTOCOL,encoding='utf8')
    save(OUT/'EXPERIMENT_REGISTRY.json',{'experiment_id':'P7_SourceRemoval','created_utc':now(),'planned_models':10,'runs':entries,'dataset':{'test_sha256':I.sha256(C.TEST_CSV)} if False else {'test_sha256':read(ROOT/'Phase6_Evaluation/EXPERIMENT_REGISTRY.json')['dataset']['test_sha256']},'primary_test_population':3073,'controls':'FrozenPhase5/Phase6','weights':weights})
    # Test hash is metadata only, no test data read for registration/calibration.
    save(OUT/'protocol_lock.json',{'definitions':{n:I.sha256(OUT/n) for n in ['EXPERIMENT_PROTOCOL.md','EXPERIMENT_REGISTRY.json','calibration.json']},'source_hashes':core_hashes(),'frozen_utc':now()})
    print('REGISTERED',weights,'target',target,flush=True)

def preflight():
    global TRAIN_GUARD
    TRAIN_GUARD=True; r=registry();checks=[]
    for weights in [(0.,2.7),(.03,0.),(.02,1.98),(1.,1.)]:
        z=torch.tensor([[1.2,.2,-.4,.7,-1.],[.1,-.3,.8,1.3,-.2]],dtype=torch.float64,requires_grad=True)
        v=weighted_loss(z,weights);s=z.exp();den=s[:,0]+weights[0]*s[:,1:3].sum(1)+weights[1]*s[:,3:].sum(1);ref=(den.log()-z[:,0]).mean();assert torch.allclose(v,ref,atol=1e-12)
        grad=torch.autograd.grad(v,z)[0];gref=torch.autograd.grad(ref,z)[0];assert torch.allclose(grad,gref,atol=1e-12)
        if weights[0]==0:assert torch.equal(grad[:,1:3],torch.zeros_like(grad[:,1:3]))
        if weights[1]==0:assert torch.equal(grad[:,3:],torch.zeros_like(grad[:,3:]))
        checks.append('loss_and_gradient_'+str(weights))
    for e in r['runs']:assert I.sha256(e['config']['tuple_file'])==e['config']['tuple_file_sha256']
    checks.append('all10tuple_hashes')
    model,tok=C.load_base_model('cuda');assert state_digest(model.state_dict())==r['runs'][0]['config']['initial_model_state_sha256'];rows,index,valid=data();a=np.load(r['runs'][0]['config']['tuple_file'],allow_pickle=False)['tuples'];group=_engine['groups'](a[0,:2])
    assert torch.cuda.is_bf16_supported()
    for weights in [r['runs'][0]['config']['loss_config']['weights'],r['runs'][1]['config']['loss_config']['weights']]:
        model.train();model.zero_grad(set_to_none=True);online=Online(weights)
        with torch.autocast('cuda',dtype=torch.bfloat16):v=forward_loss(model,tok,rows,group,'cuda',weights,online)
        v.backward();assert torch.isfinite(v) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None);d=online.finish(1,float(v.detach()));assert all(math.isfinite(x) for x in d.values())
    checks.append('actualCUDA_BF16_backward_and_zero_source_online')
    model.eval();enc=tok(['a short sentence','a somewhat longer sentence for padding'],padding=True,return_tensors='pt').to('cuda')
    with torch.no_grad():h=model(**enc).last_hidden_state;mask=enc['attention_mask'].unsqueeze(-1);pooled=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=1);assert pooled.shape==(2,384) and torch.allclose(pooled.norm(dim=1),torch.ones(2,device='cuda'),atol=1e-5)
    checks.append('mask_pooling384D_L2');assert state_digest(model.state_dict())==r['runs'][0]['config']['initial_model_state_sha256'];del model;gc.collect();torch.cuda.empty_cache()
    assert shutil.disk_usage(ROOT).free>6*2**30;checks.append('D_disk6GiB_headroom')
    save(OUT/'preflight_results.json',{'status':'passed','checks':checks,'environment':I.environment(),'utc':now(),'smoke':'forward/backward only,no optimizer,no published checkpoint'});print('PREFLIGHT',len(checks),'passed',flush=True)

def run(limit=None):
    global TRAIN_GUARD
    TRAIN_GUARD=True;r=registry();assert read(OUT/'preflight_results.json')['status']=='passed';status=read(OUT/'RUN_STATUS.json') if (OUT/'RUN_STATUS.json').exists() else {};n=0
    for e in r['runs']:
        if status.get(e['run_id'],{}).get('status')=='complete':I.validate_training(OUT/'runs'/e['run_id'],e['config']);continue
        registry();start=time.perf_counter();record={'run_id':e['run_id'],'status':'running','start_utc':now()};save(OUT/'attempts'/f'{e["run_id"]}_{time.time_ns()}.json',record)
        try:
            train(e);v=_vm['evaluate'](e);log=read(OUT/'runs'/e['run_id']/'training_log.json');record.update(status='complete',seconds=time.perf_counter()-start,train_seconds=log['seconds_total'],validation=v['metrics'],end_utc=now());status[e['run_id']]=record;save(OUT/'RUN_STATUS.json',status)
            complete=sum(v['status']=='complete' for v in status.values());save(OUT/'runtime_estimate.json',{'completed':complete,'planned':10,'last_train_seconds':log['seconds_total'],'remaining_seconds_estimate':(10-complete)*record['seconds'],'free_disk':shutil.disk_usage(ROOT).free});print('MATRIX',complete,'/10',record['validation'],flush=True)
        except Exception:
            record.update(status='failed',traceback=traceback.format_exc(),end_utc=now());save(OUT/'FAILED_ATTEMPTS'/f'{e["run_id"]}_{time.time_ns()}.json',record);raise
        n+=1
        if limit and n>=limit:break

def test_data():
    gate=read(OUT/'FINAL_CHECKPOINT_REGISTRY.json');assert gate['registry_sha256']==I.sha256(OUT/'EXPERIMENT_REGISTRY.json');assert I.sha256(C.TEST_CSV)==registry()['dataset']['test_sha256'];return C.load_test()

def testing():
    r=registry();assert all(read(OUT/'runs'/e['run_id']/'validation_manifest.json')['status']=='validation_complete' for e in r['runs']);entries=[]
    for e in r['runs']:
        d=OUT/'runs'/e['run_id'];m=I.validate_training(d,e['config']);entries.append({**e,'evaluation_id':e['run_id'],'directory':str(d),'method':e['condition'],'source_phase':'5','checkpoint_sha256':m['artifacts']['final.pt'],'index_embedding_sha256':I.sha256(d/'index_embeddings.npy')})
    freeze={'registry_sha256':I.sha256(OUT/'EXPERIMENT_REGISTRY.json'),'runs':entries,'frozen_before_new_test_predictions_utc':now()}
    if (OUT/'FINAL_CHECKPOINT_REGISTRY.json').exists():assert read(OUT/'FINAL_CHECKPOINT_REGISTRY.json')['runs']==entries
    else:save(OUT/'FINAL_CHECKPOINT_REGISTRY.json',freeze)
    source=ROOT/'Phase6_Evaluation';save(OUT/'test_population.json',read(source/'test_population.json'));save(OUT/'test_panel_manifest.json',read(source/'test_panel_manifest.json'))
    m=read(source/'test_panel_manifest.json')
    for name,key in [('test_diagnostic_tuples.csv','panel_sha256'),('tfidf_test_subsets.csv','tfidf_subset_sha256')]:
        assert I.sha256(source/'tables'/name)==m[key];I.atomic_write(OUT/'tables'/name,lambda p,name=name:p.write_bytes((source/'tables'/name).read_bytes()))
    for e in entries:_tm['evaluate'](e)
    save(OUT/'TEST_COMPLETE.json',{'status':'complete','models':10,'utc':now()})

def holm(ps):
    order=np.argsort(ps,kind='stable');out=np.zeros(len(ps));last=0.
    for k,j in enumerate(order):last=max(last,min(1.,(len(ps)-k)*ps[j]));out[j]=last
    return out

def analyze():
    r=registry();old=read(ROOT/'Phase5_Experiments/EXPERIMENT_REGISTRY.json');queries={};per=[];diagnostics=[]
    for e in r['runs']:
        d=OUT/'runs'/e['run_id'];f=pd.read_csv(d/'query_metrics.csv');m=read(d/'evaluation_manifest.json');assert I.sha256(d/'query_metrics.csv')==m['artifacts']['query_metrics.csv'];queries[(e['condition'],e['seed'])]=f
        per.extend({'condition':e['condition'],'seed':e['seed'],'split':'test','population':pop,**v} for pop,v in m['metrics'].items())
        vm=read(d/'validation_manifest.json');per.append({'condition':e['condition'],'seed':e['seed'],'split':'validation','population':'all1003',**vm['metrics']})
        online=pd.read_csv(d/'online_metrics.csv');assert len(online)==1126 and online.anchors.sum()==18000;assert np.isfinite(online.select_dtypes('number')).all().all()
        h=np.average(online.hard_probability_mass,weights=online.anchors);neg=np.average(online.negative_probability_mass,weights=online.anchors)
        diagnostics.append({'condition':e['condition'],'seed':e['seed'],'online_hard_pooled':float(h/neg),'online_negative_mass':float(neg),'active_negatives':2,'forward_slots':4})
    oldeval=read(ROOT/'Phase6_Evaluation/EXPERIMENT_REGISTRY.json')
    for e in oldeval['evaluations']:
        if e['method'] not in ['sbcl','uniform','vanilla','original_random','restricted_random']:continue
        d=ROOT/'Phase6_Evaluation/runs'/e['evaluation_id'];m=read(d/'evaluation_manifest.json');assert I.sha256(d/'query_metrics.csv')==m['artifacts']['query_metrics.csv'];queries[(e['method'],e['seed'])]=pd.read_csv(d/'query_metrics.csv')
        per.extend({'condition':e['method'],'seed':e['seed'],'split':'test','population':pop,**v,'reused_control':True} for pop,v in m['metrics'].items())
    for n,frame in [('per_seed_metrics.csv',pd.DataFrame(per)),('online_source_metrics.csv',pd.DataFrame(diagnostics))]:I.atomic_write(OUT/'tables'/n,lambda p,f=frame:f.to_csv(p,index=False))
    ids=read(OUT/'test_population.json')['duplicate_excluded_query_ids'];results=[]
    for name,right in [('C1','mixed_random_only'),('C2','mixed_hard_only')]:
        dif=np.stack([100*(queries[('sbcl',s)].set_index('query_id').loc[ids].correct.to_numpy()-queries[(right,s)].set_index('query_id').loc[ids].correct.to_numpy()) for s in SEEDS]);v=paired_stats(dif.mean(0),np.random.default_rng(7607));results.append({'contrast':name,'left':'sbcl','right':right,'mean_difference_pp':float(dif.mean()),'paired_seed_differences_pp':dif.mean(1).tolist(),'sample_sd_paired_seed_pp':float(dif.mean(1).std(ddof=1)),**v})
    for v,p in zip(results,holm([v['randomization_p'] for v in results])):v['holm2_adjusted_p']=float(p)
    save(OUT/'STATISTICAL_RESULTS.json',{'contrasts':results,'queries':3073,'fitted_pairs':5,'draws_each':10000,'query_conditional':True,'postpresentation_exploratory_extension':True,'utc':now()});print('STATISTICS',json.dumps(results),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['inspect','prepare','preflight','train','test','analyze']);p.add_argument('--allow-training',action='store_true');p.add_argument('--limit',type=int);a=p.parse_args();torch.set_num_threads(1)
    if a.action=='train' and not a.allow_training:raise PermissionError('--allow-training required')
    with threadpool_limits(limits=1):{'inspect':inspect,'prepare':prepare,'preflight':preflight,'train':lambda:run(a.limit),'test':testing,'analyze':analyze}[a.action]()
if __name__=='__main__':main()


