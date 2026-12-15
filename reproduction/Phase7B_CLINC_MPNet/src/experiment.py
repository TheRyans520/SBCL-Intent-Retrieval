"""Fourth fixed-protocol setting: CLINC150 + pinned MPNet. No search."""
from pathlib import Path
import argparse,ast,copy,gc,hashlib,importlib.util,json,math,os,shutil,sys,time,traceback
from datetime import datetime,timezone
CODE=Path(__file__).resolve().parent;OUT=CODE.parent;ROOT=OUT.parent;WORK=ROOT/'Experiment_Workspace';OLD=ROOT/'Phase6A_CLINC150';STORE=Path('artifacts/Phase7B_CLINC_MPNet')
TMP=STORE/'local/runtime';TMP.mkdir(parents=True,exist_ok=True);os.environ['TMP']=os.environ['TEMP']=str(TMP);os.environ['TORCHINDUCTOR_CACHE_DIR']=str(TMP/'torch_inductor');os.environ['MPLCONFIGDIR']=str(TMP/'matplotlib')
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(WORK/'experiment'))
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
A=module('phase7b_adapter',OLD/'src/adapter.py');A.OUT=OUT;A.CODE=CODE
PROV=A.read(ROOT/'Phase6C_MPNet/MODEL_PROVENANCE.json');PLAN=A.read(ROOT/'Phase6C_MPNet/storage_plan.json');A.C.MODEL_DIR=Path(PLAN['model_directory']);A.C.MODEL_REV=PROV['revision'];A.C.RUNS=OUT/'runs'
CORE=[Path(__file__),OLD/'src/adapter.py',OLD/'src/evaluation.py',OLD/'src/analysis.py',WORK/'phase5/losses.py',WORK/'phase5/training.py',WORK/'phase5/calibration.py',WORK/'phase6/evaluate.py',WORK/'phase6/panels.py',WORK/'phase6/inference6.py',WORK/'pilot/lexical.py']+list((WORK/'experiment').glob('*.py'))
def hashes():return {p.relative_to(ROOT).as_posix():A.I.sha256(p) for p in sorted(set(CORE))}
A.core_hashes=hashes;A.I.source_hashes=hashes
# Sole dimension adaptation to audited embedding validation.
t=ast.parse((WORK/'experiment/integrity.py').read_text(encoding='utf8'));t=ast.Module(body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='load_embeddings'],type_ignores=[])
class Dim(ast.NodeTransformer):
 def visit_Constant(self,n):return ast.copy_location(ast.Constant(768),n) if type(n.value)==int and n.value==384 else n
exec(compile(ast.fix_missing_locations(Dim().visit(t)),str(WORK/'experiment/integrity.py'),'exec'),A.I.__dict__)
sys.modules['adapter']=A
E=module('phase7b_eval',OLD/'src/evaluation.py')
# Dataset/model inputs immutable; every new write constrained to dedicated output/store.
TRAIN_GUARD=False
allowed=[OUT.resolve(),STORE.resolve()]
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] if len(args)>2 else 0
  writing=(isinstance(mode,str) and any(v in mode for v in 'wax+')) or (isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
  if writing and not any(p==r or r in p.parents for r in allowed):raise PermissionError('Independent write boundary: '+str(p))
  if TRAIN_GUARD and ((p.parent==(OLD/'data').resolve() and p.name in ['val.csv','test.csv','data_full.json']) or (OLD/'evaluation' in p.parents)):raise PermissionError('No validation/test reads during training/calibration')
sys.addaudithook(guard)
def now():return datetime.now(timezone.utc).isoformat()
def save(p,x):A.save(p,x)
def read(p):return A.read(p)
def registry():
 r=read(OUT/'EXPERIMENT_REGISTRY.json');lock=read(OUT/'protocol_lock.json')
 for n,h in lock['definitions'].items():assert A.I.sha256(OUT/n)==h,'Changed definition: '+n
 assert hashes()==lock['core_source_hashes'];assert A.I.sha256(A.C.MODEL_DIR/'model.safetensors')==PROV['weight_remote_lfs_sha256'];return r
A.registry=registry
PROTOCOL='''# Phase7B: CLINC150 + MPNet, fourth evaluated setting
Authority: 2026-12-14 user accepts post-presentation improvement plan; fourth-setting completion contingent on resources. Resource decision: >55GiB free on independent C store, original MPNet Bank loop~109min/25fits, CLINC15015000anchors suggests~3hours plus evaluation; keep full protocol, no budget reduction. New25fullfits +oneFrozenMPNet. NoAdaptive/search/newdataset/algorithm/PPT/report. All125oldfits andPhase7sourceablations preserved.

## Fixed protocol
Exact Phase6A CLINC150 official15000train,3000val,4500test,in-scope150intents. Primaryval2997/test4498 exclude only original3/2normalizedtrainoverlaps,full3000/4500secondary. Exact oldtraincsv/revision/cache/TFIDFpools/tuples/anchorpositiveorder per seed/arm, no remine. Random/Lexical/Vanilla/Uniform/FixedSBCL x13,29,43,71,101. AllTorch s, common initial MPNet; Vanilla/Uniform/Fixed identicalMixedtuples. Correct768Dmaskmean/L2,all-mpnet-base-v2 revision/provenance copied fromPhase6C,allassets hashverified. Maxlen64,tau.05,positive1,4explicitnegatives,noinbatch,AdamW2e-5/betas(.9,.999)/wd.01/eps1e-8,2epochs1876updates,effective16/micro4,BF16train/FP32eval,finalepoch,no earlystopping/configselection. CLINC1876 differsBank1126; models not optimally tuned. Current environment recorded, Python patch differshistoricalrecord; noenvmodified.

## Calibration and sources
Recompute frozenMPNet15000trainingembeddings; exact originalPhase5solver on150000Mixedtuples,five seeds x2epochs,float64dots/roots,positiveincluded,wh+wr2,pooledhardtarget.5. Uniform matchesFixedinitialmeantotalnegativeprobability. Weights frozenfullprecision beforeoutcomes, no MiniLM/Banknumericweighttransfer. No continuous50%claim, no trajectorymatch/gradientfraction claim. Reuse olddataset/cache/tuples byread-onlyjunction; newCstore holdsruns/local,newDscientificnamespace/locks. Modelassetsharedread-only,no duplicateweightdownload. Newidentitycheckpoint/config/revision/dimsha isolatescaches; internal historicalphase6a serializerfield name retainedbutpointsnewconfigfingerprint.

## Evaluation and statistics frozen before outcomes
All25fitscomplete before validation;freeze finalcheckpointSHA aftervalidation before officialtest predictions. EvaluateFrozen once (no5seedSD),samequerypanels/TFIDFsubsetsasPhase6A, originalunweighted4negativepanels,allmetricsincludingAcc1/3/5,MRR10,macrointent,fullindexmargin,hardness/diversity,actualonline allocation,calibration drift. Reuse SHA-verifieddiagnosticdefinitionCSVs,notencoderoutcomes. Nofullrankingduplication.
Primaryofficialtest4498Acc1 contrasts:C1Lexical-Random,C2Fixed-Vanilla,C3Fixed-Uniform. NewseparateHolm3family.10000sign/10000bootstrap,seed7607resetpercontrast,1000signthen1000bootstrap x10,all5fittedpairskepttogetherperquery,unadjusted95%queryCI;all5pairedseeddifferences/sampleSD. Othermetrics/populations/validation/intents/Randomcomparisonsdescriptive. BenchmarkalreadyusedbyMiniLM andprojectexploration,notuntouchedconfirmation. Completingobserved2x2coverage doesnotbyitselfestablishfactorialinteraction,architecture-onlycausation or universality;historicalBankMiniC1Torchconfound remains.

## Gates
PinnedmodelSHA/tokenizer/config/license,all25tupleSHA/sharedanchors,allmixedexacttuples,budget1876,768Dcachevalidators,CUDABF16forwardbackward,pooling,manualweightedlossandcalibrationresiduals<1e-10 beforetraining. FirstregisteredfullRandoms13 retainedasbenchmark;resourceestimateupdatesfromit. Completionrequires25validatedfinal/resume/optimizer1876steps each,30000anchors/120000storednegdraws,finiteonline/losses,strictweights_only/hash/config/source/environment/cacheidentities,26val/testsystems,primary4498/full4500and3pairedstats. Allfailures/nulls/unfavorablevaluespreserved. No automaticalgorithmdevelopment.
'''

def prepare():
 global TRAIN_GUARD
 TRAIN_GUARD=True
 if (OUT/'protocol_lock.json').exists():registry();print('ALREADY REGISTERED');return
 assert shutil.disk_usage(STORE).free>55*2**30
 for n in ['tables','logs','attempts','evaluation','figures']:(OUT/n).mkdir(parents=True,exist_ok=True)
 assert (OUT/'data').resolve()==(OLD/'data').resolve() and (OUT/'tuples').resolve()==(OLD/'tuples').resolve()
 for n in ['dataset_integrity.json','cache_manifest.json','val_population.json','test_population.json']:(OUT/n).write_bytes((OLD/n).read_bytes())
 (OUT/'MODEL_PROVENANCE.json').write_bytes((ROOT/'Phase6C_MPNet/MODEL_PROVENANCE.json').read_bytes())
 for name,meta in PROV['files'].items():
  p=A.C.MODEL_DIR/name
  if p.exists():assert A.I.sha256(p)==meta['sha256']
 assert A.I.sha256(A.C.TRAIN_CSV)==read(OUT/'dataset_integrity.json')['sha256']['train.csv']
 old=read(OLD/'EXPERIMENT_REGISTRY.json');oldlock=read(OLD/'protocol_lock.json');assert A.I.sha256(OLD/'EXPERIMENT_REGISTRY.json')==oldlock['definitions']['EXPERIMENT_REGISTRY.json']
 rows,index,_=A.data();model,tok=A.C.load_base_model('cuda');digest=A.state_digest(model.state_dict());F=A.C.encode_texts(model,tok,[r['text'] for r in rows],'cuda');assert F.shape==(15000,768)
 iid=A.I.embedding_identity(A.C.MODEL_DIR/'model.safetensors',index,'index');iid['dataset']='CLINC150';A.I.save_embeddings(OUT/'local/frozen_index.npy',F,iid,[r['category'] for r in rows]);del model;gc.collect();torch.cuda.empty_cache();parts=[];fingerprints=[]
 for seed in A.SEEDS:
  e=next(e for e in old['runs'] if e['condition']=='vanilla' and e['seed']==seed);p=Path(e['config']['tuple_file']);assert A.I.sha256(p)==e['config']['tuple_file_sha256'];a=np.load(p,allow_pickle=False)['tuples'];assert A.arrays_digest(a)==e['tuple_content_sha256']
  for b in a:parts.append(np.column_stack([np.einsum('ij,ij->i',F[b[:,0]],F[b[:,k]],dtype=np.float64) for k in range(1,6)])/A.C.TAU)
  fingerprints.append({'seed':seed,'file_sha256':A.I.sha256(p),'content_sha256':A.arrays_digest(a)})
 z=np.concatenate(parts);assert z.shape==(150000,5);cal=A.solve(z);A.I.atomic_npy(OUT/'local/calibration_logits.npy',z);cal.update(training_only=True,calibration_tuples=150000,initial_model_state_sha256=digest,frozen_index_sha256=A.I.sha256(OUT/'local/frozen_index.npy'),logits_sha256=A.I.sha256(OUT/'local/calibration_logits.npy'),tuple_fingerprints=fingerprints,encoder=PROV['repository'],revision=A.C.MODEL_REV,train_sha256=A.C.EXPECTED_SHA,utc=now());save(OUT/'calibration.json',cal)
 assets=A.I.model_assets();entries=[]
 for e in old['runs']:
  cfg=copy.deepcopy(e['config']);cfg.update(model_revision=A.C.MODEL_REV,model_assets=assets,encoder=PROV['repository'],embedding_dimension=768,stage='postpresentation_fourth_setting',initial_model_state_sha256=digest,loss_config={'formula':'auditedPhase5weightedexplicitInfoNCE','weights':cal['weights'].get(e['condition'],[1.,1.]),'positive_weight':1.},calibration_sha256=A.I.sha256(OUT/'calibration.json'),phase7b_core_source_hashes=hashes())
  entries.append({'run_id':f'P7B_{e["condition"]}_s{e["seed"]}','condition':e['condition'],'seed':e['seed'],'config':cfg,'config_fingerprint':A.I.fingerprint(cfg),'tuple_content_sha256':e['tuple_content_sha256'],'source_phase6a_run_id':e['run_id']})
 (OUT/'EXPERIMENT_PROTOCOL.md').write_text(PROTOCOL,encoding='utf8');save(OUT/'EXPERIMENT_REGISTRY.json',{'experiment_id':'P7B_CLINC_MPNet','runs':entries,'planned_fits':25,'updates_per_model':1876,'primaries':old['primaries'],'encoder':PROV,'environment':A.I.environment(),'frozen_before_outcomes_utc':now(),'weights':cal['weights']})
 save(OUT/'protocol_lock.json',{'definitions':{n:A.I.sha256(OUT/n) for n in ['EXPERIMENT_PROTOCOL.md','EXPERIMENT_REGISTRY.json','calibration.json','dataset_integrity.json','cache_manifest.json','MODEL_PROVENANCE.json','val_population.json','test_population.json']},'core_source_hashes':hashes(),'utc':now()});print('REGISTERED25',cal['weights'],flush=True)

def preflight():
 global TRAIN_GUARD
 TRAIN_GUARD=True;r=registry();checks=[];arrays={}
 for e in r['runs']:
  p=e['config']['tuple_file'];assert A.I.sha256(p)==e['config']['tuple_file_sha256'];a=np.load(p,allow_pickle=False)['tuples'];assert a.shape==(2,15000,6) and A.arrays_digest(a)==e['tuple_content_sha256'];assert e['config']['expected_updates']==1876;arrays[(e['condition'],e['seed'])]=a
 for s in A.SEEDS:
  assert all(np.array_equal(arrays[('random',s)][:,:,:2],arrays[(m,s)][:,:,:2]) for m in A.METHODS)
  assert all(np.array_equal(arrays[('vanilla',s)],arrays[(m,s)]) for m in ['uniform','sbcl'])
 checks+=['all25tupleSHA_shape_budget','all5pairedanchors_positives','exactmixedtuples']
 z=torch.tensor([[1.,.7,-.2,.3,-.4],[.5,-.3,.9,-.8,.2]],dtype=torch.float64,requires_grad=True)
 for w in read(OUT/'calibration.json')['weights'].values():
  v=A.weighted_loss(z,w);t=z.exp();ref=((t[:,0]+w[0]*t[:,1:3].sum(1)+w[1]*t[:,3:].sum(1)).log()-z[:,0]).mean();assert torch.allclose(v,ref,atol=1e-12);assert torch.allclose(torch.autograd.grad(v,z,retain_graph=True)[0],torch.autograd.grad(ref,z,retain_graph=True)[0],atol=1e-12)
 checks.append('manualweightedloss_gradients')
 model,tok=A.C.load_base_model('cuda');assert A.state_digest(model.state_dict())==r['runs'][0]['config']['initial_model_state_sha256'];rows,_,_=A.data();a=arrays[('vanilla',13)];group=A._trainns['groups'](a[0,:2]);assert torch.cuda.is_bf16_supported();A.Online.active_h=2
 with torch.autocast('cuda',dtype=torch.bfloat16):v=A.forward_loss(model,tok,rows,group,'cuda',read(OUT/'calibration.json')['weights']['sbcl'])
 v.backward();assert torch.isfinite(v) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None);checks.append('actualMPNetCUDA_BF16_backward')
 model.eval();enc=tok(['short example','a somewhat longer example sentence'],padding=True,return_tensors='pt').to('cuda')
 with torch.no_grad():h=model(**enc).last_hidden_state;mask=enc['attention_mask'].unsqueeze(-1);emb=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=1);assert emb.shape==(2,768) and torch.allclose(emb.norm(dim=1),torch.ones(2,device='cuda'),atol=1e-5)
 checks.append('maskmean768D_L2');assert A.state_digest(model.state_dict())==r['runs'][0]['config']['initial_model_state_sha256'];del model;gc.collect();torch.cuda.empty_cache()
 iid=A.I.embedding_identity(A.C.MODEL_DIR/'model.safetensors',list(range(15000)),'index');iid['dataset']='CLINC150';A.I.load_embeddings(OUT/'local/frozen_index.npy',iid);checks.append('768Dcacheidentity')
 save(OUT/'preflight_results.json',{'status':'passed','checks':checks,'environment':A.I.environment(),'utc':now()});print('PREFLIGHT',len(checks),'passed',flush=True)

def train(limit=None):
 global TRAIN_GUARD
 TRAIN_GUARD=True;r=registry();assert read(OUT/'preflight_results.json')['status']=='passed';status=read(OUT/'RUN_STATUS.json') if (OUT/'RUN_STATUS.json').exists() else {};n=0
 for e in r['runs']:
  if status.get(e['run_id'],{}).get('status')=='training_complete':A.I.validate_training(OUT/'runs'/e['run_id'],e['config']);continue
  registry();assert shutil.disk_usage(STORE).free>4*2**30;start=time.perf_counter();record={'status':'running','start_utc':now(),'run_id':e['run_id']};attempt=OUT/'attempts'/f'{e["run_id"]}_{time.time_ns()}.json';save(attempt,record);A.Online.active_h={'random':0,'lexical':4}.get(e['condition'],2)
  try:
   A.train(e);m=A.I.validate_training(OUT/'runs'/e['run_id'],e['config']);log=read(OUT/'runs'/e['run_id']/'training_log.json');record.update(status='training_complete',attempt_seconds=time.perf_counter()-start,training_seconds=log['seconds_total'],checkpoint_sha256=m['artifacts']['final.pt'],end_utc=now());save(attempt,record);status[e['run_id']]=record;save(OUT/'RUN_STATUS.json',status);done=len(status);save(OUT/'runtime_estimate.json',{'complete':done,'planned':25,'remaining_seconds_estimate':(25-done)*record['attempt_seconds'],'C_free':shutil.disk_usage(STORE).free});print('MATRIX',done,'/25',flush=True)
  except Exception:record.update(status='failed',traceback=traceback.format_exc(),end_utc=now());save(attempt,record);raise
  n+=1
  if limit and n>=limit:break

def evaluate(split):
 r=registry();assert all(read(OUT/'runs'/e['run_id']/'manifest.json')['status'] in ['training_complete','evaluation_complete'] for e in r['runs'])
 if split=='test':E.checkpoint_freeze()
 d=E.stage_dir(split);source=OLD/'evaluation'/split;oldpanel=read(source/'panel_manifest.json')
 for n,key in [('diagnostic_tuples.csv','panel_sha256'),('tfidf_subsets.csv','tfidf_subsets_sha256')]:assert A.I.sha256(source/n)==oldpanel[key];(d/n).write_bytes((source/n).read_bytes())
 (d/'panel_manifest.json').write_bytes((source/'panel_manifest.json').read_bytes())
 E.evaluate('frozen',None,'frozen',A.C.MODEL_DIR/'model.safetensors',split)
 for e in r['runs']:E.evaluate(e['condition'],e['seed'],e['run_id'],OUT/'runs'/e['run_id']/'final.pt',split,e['config'])
 per=[];query=[];panels=[]
 for dest in d.iterdir():
  if not dest.is_dir() or not (dest/'evaluation_manifest.json').exists():continue
  m=read(dest/'evaluation_manifest.json');per.extend({'method':m['method'],'seed':m['seed'],'split':split,'population':pop,**v} for pop,v in m['metrics'].items())
  for n,collection in [('query_metrics.csv',query),('panel_query_metrics.csv',panels)]:
   f=pd.read_csv(dest/n);f['method']=m['method'];f['seed']=m['seed'];collection.append(f)
 assert len(per)==52
 for name,f in [(f'{split}_per_seed_metrics.csv',pd.DataFrame(per)),(f'{split}_query_metrics.csv',pd.concat(query)),(f'{split}_panel_query_metrics.csv',pd.concat(panels))]:A.I.atomic_write(OUT/'tables'/name,lambda p,f=f:f.to_csv(p,index=False))
 agg=[]
 for (m,pop),g in pd.DataFrame(per).groupby(['method','population']):
  for metric in g.select_dtypes('number').columns:
   if metric=='seed':continue
   agg.append({'method':m,'population':pop,'metric':metric,'mean':float(g[metric].mean()),'sample_sd':float(g[metric].std(ddof=1)) if len(g)==5 else None,'models':len(g)})
 A.I.atomic_write(OUT/'tables'/f'{split}_aggregate_metrics.csv',lambda p:pd.DataFrame(agg).to_csv(p,index=False));save(d/'COMPLETION.json',{'status':'complete','systems':26,'split':split,'utc':now()})

def analyze():
 from stats import paired_stats
 r=registry();f=pd.read_csv(OUT/'tables/test_query_metrics.csv');ids=read(OUT/'test_population.json')['primary_ids'];mat={(m,int(s)):g.set_index('query_id').loc[ids] for (m,s),g in f[f.seed.notna()].groupby(['method','seed'])};results=[]
 for spec in r['primaries']:
  diff=np.stack([(mat[(spec['left'],s)].correct-mat[(spec['right'],s)].correct).to_numpy()*100 for s in A.SEEDS]);results.append({**spec,'mean_difference_pp':float(diff.mean()),'paired_seed_differences_pp':diff.mean(1).tolist(),'paired_seed_sd_pp':float(diff.mean(1).std(ddof=1)),**paired_stats(diff.mean(0),np.random.default_rng(7607))})
 for v,p in zip(results,A.holm([v['randomization_p'] for v in results])):v['holm3_adjusted_p']=float(p)
 save(OUT/'STATISTICAL_RESULTS.json',{'contrasts':results,'queries':len(ids),'draws_each':10000,'query_conditional':True,'postpresentation_extension':True,'utc':now()});print('STATS',json.dumps(results),flush=True)
 online=[];resource=[]
 for e in r['runs']:
  d=OUT/'runs'/e['run_id'];m=A.I.validate_training(d,e['config']);f=pd.read_csv(d/'online_metrics.csv');n=f.anchors;log=read(d/'training_log.json');online.append({'condition':e['condition'],'seed':e['seed'],'pooled_hard_fraction':float((n*f.hard_probability_mass).sum()/(n*f.negative_probability_mass).sum()),'tuple_mean_hard_fraction':float(np.average(f.hard_fraction_per_tuple,weights=n)),'mean_negative_mass':float(np.average(f.negative_probability_mass,weights=n))});resource.append({'condition':e['condition'],'seed':e['seed'],'updates':log['updates'],'training_seconds':log['seconds_total'],'peak_allocated_GiB':log['peak_memory_allocated_gb'],'peak_reserved_GiB':log['peak_memory_reserved_gb']})
 for n,f in [('online_source_metrics.csv',pd.DataFrame(online)),('training_resources.csv',pd.DataFrame(resource))]:A.I.atomic_write(OUT/'tables'/n,lambda p,f=f:f.to_csv(p,index=False))

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','preflight','train','val','test','analyze']);p.add_argument('--allow-training',action='store_true');p.add_argument('--limit',type=int);a=p.parse_args();torch.set_num_threads(1)
 if a.action=='train' and not a.allow_training:raise PermissionError('--allow-training required')
 with threadpool_limits(limits=1):{'prepare':prepare,'preflight':preflight,'train':lambda:train(a.limit),'val':lambda:evaluate('val'),'test':lambda:evaluate('test'),'analyze':analyze}[a.action]()
if __name__=='__main__':main()

