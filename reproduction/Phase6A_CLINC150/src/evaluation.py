"""Official-split adapter: audited encoding/ranking/metrics/panel procedures reused."""
import gc,json,time,types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import adapter as P

_ns={'np':np};P.reuse(P.WORK/'phase6/shared6.py',['signal','describe'],_ns)
signal=_ns['signal'];describe=_ns['describe']
_metrics={'P':types.SimpleNamespace(describe=describe)}
P.reuse(P.WORK/'phase6/evaluate.py',['population_metrics'],_metrics);population_metrics=_metrics['population_metrics']

def stage_dir(split):
    d=P.OUT/'evaluation'/split;d.mkdir(parents=True,exist_ok=True);return d

def panels(split):
    assert P.I.sha256(P.OUT/f'data/{split}.csv')==P.read(P.OUT/'dataset_integrity.json')['sha256'][split+'.csv']
    d=stage_dir(split);anchor=P.C.load_csv(P.OUT/f'data/{split}.csv');train,index,_=P.data();path=d/'diagnostic_tuples.csv'
    assert {q['category'] for q in anchor}=={r['category'] for r in train}
    if not path.exists():
        tuples,tf=P.construct(anchor,list(range(len(anchor))),train,index);P.I.atomic_write(path,lambda p:tuples.to_csv(p,index=False));P.I.atomic_write(d/'tfidf_subsets.csv',lambda p:tf.to_csv(p,index=False))
        P.save(d/'panel_manifest.json',{'split':split,'anchors':len(anchor),'rows':len(tuples),'train_only_candidates':True,'procedure_source_sha256':P.I.sha256(P.WORK/'phase6/panels.py'),'panel_sha256':P.I.sha256(path),'tfidf_subsets_sha256':P.I.sha256(d/'tfidf_subsets.csv'),'before_encoder_outcomes_utc':P.now()})
    m=P.read(d/'panel_manifest.json');assert m['panel_sha256']==P.I.sha256(path) and m['tfidf_subsets_sha256']==P.I.sha256(d/'tfidf_subsets.csv')
    return anchor,pd.read_csv(path),pd.read_csv(d/'tfidf_subsets.csv')

def checkpoint_freeze():
    r=P.registry();entries=[]
    for e in r['runs']:
        d=P.OUT/'runs'/e['run_id'];m=P.I.validate_training(d,e['config']);v=P.read(stage_dir('val')/e['run_id']/'evaluation_manifest.json')
        assert v['status']=='complete' and v['checkpoint_sha256']==m['artifacts']['final.pt']
        entries.append({'run_id':e['run_id'],'checkpoint_sha256':m['artifacts']['final.pt'],'validation_manifest_sha256':P.I.sha256(stage_dir('val')/e['run_id']/'evaluation_manifest.json')})
    target=P.OUT/'FINAL_CHECKPOINT_REGISTRY.json';value={'frozen_before_new_test_predictions_utc':P.now(),'runs':entries,'training_registry_sha256':P.I.sha256(P.OUT/'EXPERIMENT_REGISTRY.json'),'evaluation_source_sha256':P.I.sha256(__file__)}
    if target.exists():
        old=P.read(target);assert old['runs']==entries and old['evaluation_source_sha256']==value['evaluation_source_sha256']
    else:P.save(target,value)
    return value

def evaluate(method,seed,runid,checkpoint,split,config=None):
    d=stage_dir(split)/runid;d.mkdir(exist_ok=True);commit=d/'evaluation_manifest.json'
    if commit.exists():
        m=P.read(commit);assert m['checkpoint_sha256']==P.I.sha256(checkpoint) if checkpoint else m['checkpoint_sha256']=='not_neural'
        assert m['evaluation_source_sha256']==P.I.sha256(__file__)
        for n,h in m['artifacts'].items():assert P.I.sha256(d/n)==h
        return m
    start=time.perf_counter();anchors,tuples,tf=panels(split);train,index,_=P.data();labels=np.array([r['category'] for r in train]);count=len(anchors);torchD=None;model=None
    if method=='tfidf':
        X,terms,idf=P.fitted_lexical(train,index);D=None;Q=None
    else:
        checkpoint=Path(checkpoint);cp_sha=P.I.sha256(checkpoint);cache=P.OUT/'local' if method=='frozen' else P.OUT/'runs'/runid
        ipath=P.OUT/'local/frozen_index.npy' if method=='frozen' else cache/'index_embeddings.npy'
        iid=P.I.embedding_identity(checkpoint,index,'index');iid['dataset']='CLINC150'
        if config:iid['phase6a_config_fingerprint']=P.I.fingerprint(config)
        qid=P.I.embedding_identity(checkpoint,list(range(count)),split);qid.update(dataset='CLINC150',query_file_sha256=P.I.sha256(P.OUT/f'data/{split}.csv'),training_registry_sha256=P.I.sha256(P.OUT/'EXPERIMENT_REGISTRY.json'))
        qpath=d/'query_embeddings.npy'
        if not ipath.exists() or not qpath.exists():
            model,tok=P.C.load_base_model('cuda')
            if method!='frozen':model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
            model.eval()
        if ipath.exists():D=P.I.load_embeddings(ipath,iid)
        else:D=P.C.encode_texts(model,tok,[r['text'] for r in train],'cuda');P.I.save_embeddings(ipath,D,iid,labels.tolist())
        if qpath.exists():Q=P.I.load_embeddings(qpath,qid)
        else:Q=P.C.encode_texts(model,tok,[r['text'] for r in anchors],'cuda');P.I.save_embeddings(qpath,Q,qid,[r['category'] for r in anchors])
        torchD=torch.from_numpy(D).cuda()
    records=[];queries=[]
    for first in range(0,count,128):
        if method=='tfidf':scores=np.stack([(P.query_vector(q['text'],terms,idf)@X.T).toarray().ravel() for q in anchors[first:first+128]])
        else:
            with torch.inference_mode():scores=(torch.from_numpy(Q[first:first+128]).cuda()@torchD.T).cpu().numpy()
        order=P.C.rank_scores(scores,P.N)
        for j,ranked in enumerate(order):
            i=first+j;gold=anchors[i]['category'];relevant=labels==gold;rank=int(np.flatnonzero(labels[ranked]==gold)[0])+1;rr=1/rank if rank<=10 else 0.
            hits=[{'row':int(k),'label':str(labels[k]),'score':round(float(scores[j,k]),12)} for k in ranked[:10]]
            records.append({'query_id':i,'gold':gold,'top10':hits,'rr10':rr})
            queries.append({'query_id':i,'gold':gold,'correct':int(rank==1),'acc3':int(rank<=3),'acc5':int(rank<=5),'rr10':rr,'first_relevant_rank':rank,'top1_row':int(ranked[0]),'top1_label':str(labels[ranked[0]]),'margin':float(scores[j,relevant].max()-scores[j,~relevant].max())})
    q=pd.DataFrame(queries).merge(tf,on='query_id',validate='one_to_one');panelrows=[]
    for name in ['random','lexical']:
        t=tuples[tuples.panel==name].set_index('query_id').loc[list(range(count))];pos=t.positive_row.to_numpy();neg=t[[f'negative_{k}_row' for k in range(1,5)]].to_numpy()
        if method=='tfidf':
            p=np.array([(P.query_vector(q['text'],terms,idf)@X[int(pos[i])].T).toarray()[0,0] for i,q in enumerate(anchors)])
            n=np.array([(P.query_vector(q['text'],terms,idf)@X[neg[i]].T).toarray().ravel() for i,q in enumerate(anchors)])
        else:p=np.einsum('ij,ij->i',Q,D[pos],dtype=float);n=np.einsum('ij,ikj->ik',Q,D[neg],dtype=float)
        v=signal(p,n);panelrows.extend({'query_id':i,'panel':name,'loss':float(v['loss'][i]),'margin':float(v['margin'][i])} for i in range(count))
    p=pd.DataFrame(panelrows);pop=P.read(P.OUT/f'{split}_population.json');metrics={name:population_metrics(q,p,ids) for name,ids in [('complete',pop['all_ids']),('duplicate_excluded',pop['primary_ids'])]}
    P.I.atomic_write(d/'predictions_top10.jsonl',lambda p:p.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8'))
    for name,f in [('query_metrics.csv',q),('panel_query_metrics.csv',p)]:P.I.atomic_write(d/name,lambda p,f=f:f.to_csv(p,index=False))
    P.save(d/'metrics.json',metrics)
    names=['predictions_top10.jsonl','query_metrics.csv','panel_query_metrics.csv','metrics.json']+(['query_embeddings.npy','query_embeddings.json'] if method!='tfidf' else [])
    m={'status':'complete','method':method,'seed':seed,'run_id':runid,'split':split,'checkpoint_sha256':P.I.sha256(checkpoint) if checkpoint else 'not_neural','config_fingerprint':P.I.fingerprint(config) if config else None,'metrics':metrics,'seconds':time.perf_counter()-start,'evaluation_source_sha256':P.I.sha256(__file__),'panel_manifest_sha256':P.I.sha256(stage_dir(split)/'panel_manifest.json'),'query_data_sha256':P.I.sha256(P.OUT/f'data/{split}.csv'),'training_registry_sha256':P.I.sha256(P.OUT/'EXPERIMENT_REGISTRY.json'),'artifacts':{n:P.I.sha256(d/n) for n in names}}
    if method!='tfidf':m.update(index_embedding_sha256=P.I.sha256(ipath),index_metadata_sha256=P.I.sha256(ipath.with_suffix('.json')),index_file=str(ipath))
    P.save(commit,m);del model,torchD;gc.collect();torch.cuda.empty_cache();print('COMPLETE EVAL',split,runid,round(metrics['duplicate_excluded']['acc1']*100,4),flush=True);return m

def main(split):
    r=P.registry();assert P.read(P.OUT/'preflight_results.json')['status']=='passed'
    if split=='test':checkpoint_freeze()
    elif not all((P.OUT/'runs'/e['run_id']/'final.pt').exists() for e in r['runs']):raise ValueError('All registered training must complete before validation')
    panels(split)
    evaluate('tfidf',None,'tfidf',None,split);evaluate('frozen',None,'frozen',P.C.MODEL_DIR/'model.safetensors',split)
    for e in r['runs']:
        d=P.OUT/'runs'/e['run_id'];m=P.I.validate_training(d,e['config'])
        if split=='test':assert m['artifacts']['final.pt']==next(x for x in P.read(P.OUT/'FINAL_CHECKPOINT_REGISTRY.json')['runs'] if x['run_id']==e['run_id'])['checkpoint_sha256']
        evaluate(e['condition'],e['seed'],e['run_id'],d/'final.pt',split,e['config'])
    manifests=[P.read(d/'evaluation_manifest.json') for d in stage_dir(split).iterdir() if d.is_dir() and (d/'evaluation_manifest.json').exists()];assert len(manifests)==27
    per=[];query=[];panel=[]
    for m in manifests:
        per.extend({'method':m['method'],'seed':m['seed'],'population':pop,'split':split,**v} for pop,v in m['metrics'].items())
        for name,collection in [('query_metrics.csv',query),('panel_query_metrics.csv',panel)]:
            f=pd.read_csv(stage_dir(split)/m['run_id']/name);f['method']=m['method'];f['seed']=m['seed'];collection.append(f)
    P.table(f'tables/{split}_per_seed_metrics.csv',per);P.table(f'tables/{split}_query_metrics.csv',pd.concat(query));P.table(f'tables/{split}_panel_query_metrics.csv',pd.concat(panel))
    agg=[]
    for (method,pop),g in pd.DataFrame(per).groupby(['method','population']):
        for metric in g.select_dtypes('number').columns:
            if metric=='seed':continue
            agg.append({'split':split,'method':method,'population':pop,'metric':metric,'mean':float(g[metric].mean()),'sample_sd':float(g[metric].std(ddof=1)) if len(g)>1 else None,'n_models':len(g),'n_seeds':5 if len(g)==5 else 0})
    P.table(f'tables/{split}_aggregate_metrics.csv',agg);P.save(stage_dir(split)/'COMPLETION.json',{'status':'complete','systems':27,'fitted_models':25,'baselines':2,'evaluation_seconds':sum(m['seconds'] for m in manifests),'utc':P.now()})

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('split',choices=['val','test']);args=p.parse_args();torch.set_num_threads(1)
    with threadpool_limits(limits=1):main(args.split)
