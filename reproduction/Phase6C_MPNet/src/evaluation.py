"""Reuse audited Banking77 validation/test kernels; add a single FrozenMPNet baseline."""
import ast,gc,json,os,time,types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import adapter as P
from retrieval_metrics import metrics,aligned_predictions
P.CONDITIONS={m:{'h':{'random':0,'lexical':4}.get(m,2)} for m in P.METHODS}
_shared={'np':np};P.reuse(P.WORK/'phase6/shared6.py',['signal','describe'],_shared);P.signal=_shared['signal'];P.describe=_shared['describe'];P.train_data=P.data
_vm={'P':P,'np':np,'pd':pd,'torch':torch,'time':time,'json':json,'Path':Path,'metrics':metrics,'aligned_predictions':aligned_predictions,'__file__':str(P.WORK/'phase5/evaluation.py')};P.reuse(P.WORK/'phase5/evaluation.py',['evaluate'],_vm,runpath=True,identity=True)
_pop={'P':P};P.reuse(P.WORK/'phase6/evaluate.py',['population_metrics'],_pop);population_metrics=_pop['population_metrics']
_geom={'np':np};P.reuse(P.ROOT/'Phase3_Analysis/src/shared.py',['signal','describe'],_geom);P.reuse(P.ROOT/'Phase3_Analysis/src/m04_geometry.py',['geometry'],_geom);P.reuse(P.WORK/'phase5/analysis_shared.py',['positions','distinct'],_geom)
A=types.SimpleNamespace(P=P,__file__=__file__,table=P.table,**{k:_geom[k] for k in ['signal','describe','geometry','positions','distinct']})
_diag={'P':P,'A':A,'np':np,'pd':pd,'torch':torch,'time':time,'probabilities':P._cal['probabilities'],'__file__':str(P.WORK/'phase5/diagnostics.py')};P.reuse(P.WORK/'phase5/diagnostics.py',['embeddings','tuple_snapshot','run','collect'],_diag,runpath=True,identity=True)
# The reused diagnostic identity must name the MPNet reference actually supplied.
class FrozenReference(ast.NodeTransformer):
    def visit_BinOp(self,node):
        node=self.generic_visit(node)
        if isinstance(node.op,ast.Div) and isinstance(node.left,ast.Attribute) and isinstance(node.left.value,ast.Name) and node.left.value.id=='P' and node.left.attr=='ROOT' and isinstance(node.right,ast.Constant) and node.right.value in ['Phase2_Verification/embeddings/frozen/index_embeddings.npy','Phase2_Verification/embeddings/frozen/index_embeddings.json']:
            node.left.attr='ASSETS';node.right.value='frozen_index'+Path(node.right.value).suffix
        return node
_tree=ast.parse((P.WORK/'phase5/diagnostics.py').read_text(encoding='utf-8'));_tree=ast.Module(body=[n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='run'],type_ignores=[]);_tree=FrozenReference().visit(P.Adapt(runpath=True,identity=True).visit(_tree));exec(compile(ast.fix_missing_locations(_tree),str(P.WORK/'phase5/diagnostics.py'),'exec'),_diag)
def test_data():
    gate=P.read(P.OUT/'test_gate.json');assert P.I.sha256(P.OUT/'FINAL_EVALUATION_REGISTRY.json')==gate['registry_sha256'];assert P.I.sha256(P.C.TEST_CSV)==P.registry()['dataset']['test_sha256'];return P.C.load_test()
P.test_data=test_data
_test={'P':P,'np':np,'pd':pd,'torch':torch,'time':time,'json':json,'Path':Path,'gc':gc,'population_metrics':population_metrics,'__file__':str(P.WORK/'phase6/evaluate.py')};P.reuse(P.WORK/'phase6/evaluate.py',['evaluate'],_test,runpath=True)

def check_analysis_sources():
    lock=P.read(P.OUT/'ANALYSIS_IMPLEMENTATION.json')
    for name,sha in lock['outcome_implementation_sources'].items():assert P.I.sha256(P.ROOT/name)==sha,'Outcome implementation changed: '+name

def frozen(split):
    directory=P.ASSETS/'frozen';directory.mkdir(exist_ok=True);commit=directory/(split+'_manifest.json')
    if commit.exists():
        m=P.read(commit)
        for n,h in m['artifacts'].items():assert P.I.sha256(directory/n)==h
        return m
    start=time.perf_counter();rows,index,valid=P.data();anchors=[rows[i] for i in valid] if split=='val' else test_data();ids=valid if split=='val' else list(range(3080));gold=[x['category'] for x in anchors];cp=P.C.MODEL_DIR/'model.safetensors';D=P.I.load_embeddings(P.ASSETS/'frozen_index.npy',P.I.embedding_identity(cp,index,'index'));labels=np.array([rows[i]['category'] for i in index]);qpath=directory/(split+'_embeddings.npy');iid=P.I.embedding_identity(cp,ids,split)
    if split=='test':iid['test_sha256']=P.registry()['dataset']['test_sha256']
    if qpath.exists():Q=P.I.load_embeddings(qpath,iid)
    else:
        model,tok=P.C.load_base_model('cuda');Q=P.C.encode_texts(model,tok,[r['text'] for r in anchors],'cuda');P.I.save_embeddings(qpath,Q,iid,gold);del model;gc.collect();torch.cuda.empty_cache()
    doc=torch.from_numpy(D).cuda();records=[];query=[]
    for first in range(0,len(ids),128):
        with torch.inference_mode():scores=(torch.from_numpy(Q[first:first+128]).cuda()@doc.T).cpu().numpy()
        order=P.C.rank_scores(scores,9000)
        for j,ranked in enumerate(order):
            i=first+j;relevant=labels==gold[i];rank=int(np.flatnonzero(labels[ranked]==gold[i])[0])+1;rr=1/rank if rank<=10 else 0.;top=[{'row':int(index[k]),'label':str(labels[k]),'score':round(float(scores[j,k]),12)} for k in ranked[:10]]
            records.append({'query_id':int(ids[i]),'gold':gold[i],'top1_correct':rank==1,'rr10':rr,'top10':top});query.append({'query_id':int(ids[i]),'gold':gold[i],'correct':int(rank==1),'acc3':int(rank<=3),'acc5':int(rank<=5),'rr10':rr,'margin':float(scores[j,relevant].max()-scores[j,~relevant].max()),'top1_row':top[0]['row'],'top1_label':top[0]['label']})
    q=pd.DataFrame(query);panelpath=P.ROOT/'Phase3_Analysis/tables/m03_validation_diagnostic_tuples.csv' if split=='val' else P.OUT/'tables/test_diagnostic_tuples.csv';panels=pd.read_csv(panelpath);pos={r:k for k,r in enumerate(index)};pq=[]
    for name in ['random','lexical']:
        t=panels[panels.panel==name].set_index('query_id').loc[ids];positive=np.array([pos[int(v)] for v in t.positive_row]);negative=np.array([[pos[int(v)] for v in line] for line in t[[f'negative_{i}_row' for i in range(1,5)]].to_numpy()]);v=P.signal(np.einsum('ij,ij->i',Q,D[positive],dtype=float),np.einsum('ij,ikj->ik',Q,D[negative],dtype=float));pq.extend({'query_id':int(qid),'panel':name,'loss':float(v['loss'][i]),'margin':float(v['margin'][i])} for i,qid in enumerate(ids))
    panel=pd.DataFrame(pq);pop={'validation_all1003':ids} if split=='val' else {'all_test':P.read(P.OUT/'test_population.json')['all_query_ids'],'duplicate_excluded':P.read(P.OUT/'test_population.json')['duplicate_excluded_query_ids']};measure={k:population_metrics(q,panel,take) for k,take in pop.items()}
    for name,f in [(split+'_query_metrics.csv',q),(split+'_panel_query_metrics.csv',panel)]:P.I.atomic_write(directory/name,lambda p,f=f:f.to_csv(p,index=False))
    P.I.atomic_write(directory/('predictions_'+split+'.jsonl'),lambda p:p.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8'));P.save(directory/(split+'_metrics.json'),measure)
    names=[split+'_query_metrics.csv',split+'_panel_query_metrics.csv','predictions_'+split+'.jsonl',split+'_metrics.json',split+'_embeddings.npy',split+'_embeddings.json'];m={'status':'complete','condition':'frozen','split':split,'checkpoint_sha256':P.I.sha256(cp),'metrics':measure,'seconds':time.perf_counter()-start,'source_sha256':P.I.sha256(__file__),'artifacts':{n:P.I.sha256(directory/n) for n in names}};P.save(commit,m);del doc;gc.collect();torch.cuda.empty_cache();print('FROZENBASELINE',split,'complete',flush=True);return m

def validation():
    r=P.registry();rows,index,valid=P.data();labels=sorted({v['category'] for v in rows});lid={v:i for i,v in enumerate(labels)};pos={a:i for i,a in enumerate(index)};y=np.array([lid[rows[a]['category']] for a in index]);context=(rows,index,valid,labels,pos,y);F=np.load(P.ASSETS/'frozen_index.npy',allow_pickle=False)
    for e in r['runs']:P.validate(e);_vm['evaluate'](e);_diag['run'](e,F,context,P.ROOT/'Phase3_Analysis/tables/m03_validation_diagnostic_tuples.csv')
    assert _diag['collect'](r)==25;fm=frozen('val');raw=pd.read_csv(P.OUT/'tables/per_seed_metrics_diagnostics.csv');per=[];queries=[]
    for e in r['runs']:
        d=P.RUNS/e['run_id'];g=raw[(raw.condition==e['condition'])&(raw.seed==e['seed'])].iloc[0];q=pd.read_csv(d/'validation_queries.csv');q['condition']=e['condition'];q['seed']=e['seed'];k=q.first_relevant_rank_at10.to_numpy();q['rr10']=np.divide(1.,k,out=np.zeros(len(k),float),where=k>0);q['acc3']=((k>0)&(k<=3)).astype(int);q['acc5']=((k>0)&(k<=5)).astype(int);queries.append(q)
        per.append({'condition':e['condition'],'seed':e['seed'],'split':'validation','population':'validation_all1003','queries':1003,'acc1':g.top1_acc,'acc3':g.acc3,'acc5':g.acc5,'mrr10':g.mrr10,'macro_intent_accuracy':float(q.groupby('gold').correct.mean().mean()),'lexical_panel_loss':g.lexical_loss,'lexical_panel_margin':g.lexical_positive_negative_margin,'random_panel_loss':g.random_loss,'random_panel_margin':g.random_positive_negative_margin,'retrieval_margin_mean':g.margin_mean})
    f=pd.read_csv(P.ASSETS/'frozen/val_query_metrics.csv');f['condition']='frozen';f['seed']=None;queries.append(f);per.append({'condition':'frozen','seed':None,'split':'validation','population':'validation_all1003',**fm['metrics']['validation_all1003']});P.table('val_per_seed_metrics.csv',per);P.table('val_query_metrics.csv',pd.concat(queries));aggregate(per,'val');P.save(P.OUT/'VALIDATION_COMPLETE.json',{'status':'complete','systems':26,'fitted_models':25,'utc':P.now()})

def freeze_test():
    assert P.read(P.OUT/'VALIDATION_COMPLETE.json')['status']=='complete';evaluations=[]
    for e in P.registry()['runs']:
        m=P.validate(e);d=P.RUNS/e['run_id'];vm=P.read(d/'validation_manifest.json');assert vm['status']=='validation_complete'
        evaluations.append({**e,'evaluation_id':e['run_id'],'method':e['condition'],'directory':str(d),'source_phase':'6c','checkpoint_sha256':m['artifacts']['final.pt'],'index_embedding_sha256':P.I.sha256(d/'index_embeddings.npy'),'validation_manifest_sha256':P.I.sha256(d/'validation_manifest.json')})
    target=P.OUT/'FINAL_EVALUATION_REGISTRY.json'
    if target.exists():assert P.read(target)['evaluations']==evaluations
    else:P.save(target,{'frozen_before_new_test_predictions_utc':P.now(),'evaluations':evaluations,'source_sha256':P.I.sha256(__file__),'test_primary3073_secondary3080':True})
    P.save(P.OUT/'test_gate.json',{'registry_sha256':P.I.sha256(target),'utc':P.now()});return evaluations

def testing():
    entries=freeze_test();test=test_data();rows,index,valid=P.data();norms={P.C.pilot.normalize(rows[i]['text']) for i in index};overlap=[i for i,r in enumerate(test) if P.C.pilot.normalize(r['text']) in norms];old=P.ROOT/'Phase6_Evaluation';population=P.read(old/'test_population.json');assert population['overlap_query_ids']==overlap and len(overlap)==7;P.save(P.OUT/'test_population.json',population)
    manifest=P.read(old/'test_panel_manifest.json')
    for name,key in [('test_diagnostic_tuples.csv','panel_sha256'),('tfidf_test_subsets.csv','tfidf_subset_sha256')]:
        path=old/'tables'/name;assert P.I.sha256(path)==manifest[key];P.I.atomic_write(P.OUT/'tables'/name,lambda p,path=path:p.write_bytes(path.read_bytes()))
    P.save(P.OUT/'test_panel_manifest.json',{'source':'UnchangedPhase6Banking77testdefinitions','source_manifest_sha256':P.I.sha256(old/'test_panel_manifest.json'),'panel_sha256':P.I.sha256(P.OUT/'tables/test_diagnostic_tuples.csv'),'tfidf_subset_sha256':P.I.sha256(P.OUT/'tables/tfidf_test_subsets.csv'),'frozen_before_MPNet_test_panel_outcomes':True});fm=frozen('test');per=[];queries=[]
    for e in entries:
        m=_test['evaluate'](e);per.extend({'condition':e['condition'],'seed':e['seed'],'split':'test','population':pop,**v} for pop,v in m['metrics'].items());q=pd.read_csv(P.RUNS/e['run_id']/'query_metrics.csv');q['condition']=e['condition'];q['seed']=e['seed'];queries.append(q)
    f=pd.read_csv(P.ASSETS/'frozen/test_query_metrics.csv');f['condition']='frozen';f['seed']=None;queries.append(f);per.extend({'condition':'frozen','seed':None,'split':'test','population':pop,**v} for pop,v in fm['metrics'].items());P.table('test_per_seed_metrics.csv',per);P.table('test_query_metrics.csv',pd.concat(queries));aggregate(per,'test');P.save(P.OUT/'TEST_COMPLETE.json',{'status':'complete','systems':26,'fitted_models':25,'utc':P.now()})

def aggregate(rows,tag):
    output=[]
    for (condition,pop),g in pd.DataFrame(rows).groupby(['condition','population']):
        for key in g.select_dtypes('number').columns:
            if key=='seed':continue
            output.append({'condition':condition,'population':pop,'metric':key,'mean':float(g[key].mean()),'sample_sd':float(g[key].std(ddof=1)) if len(g)==5 else None,'n_fitted_seeds':5 if len(g)==5 else 0,'n_models':len(g)})
    P.table(tag+'_aggregate_metrics.csv',output)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=['val','test']);args=ap.parse_args();torch.set_num_threads(1);check_analysis_sources()
    with threadpool_limits(limits=1):{'val':validation,'test':testing}[args.split]()
