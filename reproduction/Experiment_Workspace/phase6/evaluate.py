"""25 frozen checkpoints, reused compatible index embeddings, test-only evaluation."""
import gc
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import shared6 as P

def population_metrics(q,panels,ids):
    a=q.set_index('query_id').loc[ids];d={'queries':len(a),'acc1':float(a.correct.mean()),'acc3':float(a.acc3.mean()),'acc5':float(a.acc5.mean()),'mrr10':float(a.rr10.mean()),
        'macro_intent_accuracy':float(a.groupby('gold').correct.mean().mean()),**{f'retrieval_margin_{k}':v for k,v in P.describe(a.margin).items()}}
    for name in ['random','lexical']:
        t=panels[panels.panel==name].set_index('query_id').loc[ids];d[name+'_panel_loss']=float(t.loss.mean());d[name+'_panel_margin']=float(t.margin.mean())
    return d

def evaluate(e):
    dest=P.OUT/'runs'/e['evaluation_id'];dest.mkdir(exist_ok=True);commit=dest/'evaluation_manifest.json'
    if commit.exists():
        m=P.read(commit);assert m['checkpoint_sha256']==e['checkpoint_sha256'] and m['status']=='complete'
        for name,sha in m['artifacts'].items():assert P.I.sha256(dest/name)==sha
        return m
    start=time.perf_counter();source=Path(e['directory']);weights=source/'final.pt';assert P.I.sha256(weights)==e['checkpoint_sha256']
    P.I.validate_training(source,e['config']);train,index,valid=P.train_data();test=P.test_data();labels=np.array([train[i]['category'] for i in index]);pos={r:k for k,r in enumerate(index)}
    identity=P.I.embedding_identity(weights,index,'index');identity[f'phase{e["source_phase"]}_config_fingerprint']=e['config_fingerprint']
    assert P.I.sha256(source/'index_embeddings.npy')==e['index_embedding_sha256'];D=P.I.load_embeddings(source/'index_embeddings.npy',identity)
    torch.cuda.reset_peak_memory_stats();model,tok=P.C.load_base_model('cuda');state=torch.load(weights,map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);model.eval();del state
    qidentity=P.I.embedding_identity(weights,list(range(3080)),'test');qidentity.update(test_sha256=P.registry()['dataset']['test_sha256'],phase6_registry_sha256=P.I.sha256(P.OUT/'EXPERIMENT_REGISTRY.json'))
    qfile=dest/'test_embeddings.npy'
    if qfile.exists():Q=P.I.load_embeddings(qfile,qidentity)
    else:
        Q=P.C.encode_texts(model,tok,[q['text'] for q in test],'cuda');P.I.save_embeddings(qfile,Q,qidentity,[q['category'] for q in test])
    torchD=torch.from_numpy(D).cuda();records=[];queries=[]
    for first in range(0,3080,128):
        with torch.inference_mode():score=(torch.from_numpy(Q[first:first+128]).cuda()@torchD.T).cpu().numpy()
        order=P.C.rank_scores(score,9000)
        for j,ranked in enumerate(order):
            qid=first+j;gold=test[qid]['category'];relevant=labels==gold;rounded=np.round(score[j].astype(float),12)
            rank=int(np.flatnonzero(labels[ranked]==gold)[0])+1;correct=rank==1;rr=1/rank if rank<=10 else 0.
            rel=rounded[relevant].max();non=rounded[~relevant].max();rrow=index[int(np.flatnonzero(relevant&(rounded==rel))[0])];nrow=index[int(np.flatnonzero((~relevant)&(rounded==non))[0])]
            assert correct==(rel>non or rel==non and rrow<nrow)
            hits=[{'row':int(index[k]),'label':str(labels[k]),'score':float(round(float(score[j,k]),12))} for k in ranked[:10]]
            records.append({'query_id':qid,'gold':gold,'top1_correct':correct,'rr10':rr,'top10':hits})
            queries.append({'query_id':qid,'gold':gold,'correct':int(correct),'acc3':int(rank<=3),'acc5':int(rank<=5),'rr10':rr,'first_relevant_rank':rank,
                'top1_row':hits[0]['row'],'top1_label':hits[0]['label'],'max_relevant':float(score[j,relevant].max()),'max_nonrelevant':float(score[j,~relevant].max()),
                'margin':float(score[j,relevant].max()-score[j,~relevant].max()),'rounded_tie':bool(rel==non)})
    tf=pd.read_csv(P.OUT/'tables/tfidf_test_subsets.csv');q=pd.DataFrame(queries).merge(tf,on='query_id',validate='one_to_one')
    tuples=pd.read_csv(P.OUT/'tables/test_diagnostic_tuples.csv');panelrows=[]
    for name in ['random','lexical']:
        t=tuples[tuples.panel==name].set_index('query_id').loc[list(range(3080))]
        p=np.array([pos[int(i)] for i in t.positive_row]);n=np.array([[pos[int(i)] for i in r] for r in t[[f'negative_{k}_row' for k in range(1,5)]].to_numpy()])
        positive=np.einsum('ij,ij->i',Q,D[p],dtype=float);negative=np.einsum('ij,ikj->ik',Q,D[n],dtype=float);v=P.signal(positive,negative)
        panelrows.extend({'query_id':i,'panel':name,'loss':float(v['loss'][i]),'margin':float(v['margin'][i])} for i in range(3080))
    panel=pd.DataFrame(panelrows);population=P.read(P.OUT/'test_population.json');metrics={name:population_metrics(q,panel,ids) for name,ids in [('all_test',population['all_query_ids']),('duplicate_excluded',population['duplicate_excluded_query_ids'])]}
    P.I.atomic_write(dest/'predictions_test.jsonl',lambda p:p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8'))
    for name,frame in [('query_metrics.csv',q),('panel_query_metrics.csv',panel)]:P.I.atomic_write(dest/name,lambda p,frame=frame:frame.to_csv(p,index=False))
    P.save(dest/'metrics.json',metrics);P.save(dest/'checkpoint_manifest.json',e)
    m={'status':'complete','evaluation_id':e['evaluation_id'],'method':e['method'],'seed':e['seed'],'checkpoint_sha256':e['checkpoint_sha256'],
        'index_reused':str(source/'index_embeddings.npy'),'index_sha256':e['index_embedding_sha256'],'config_fingerprint':e['config_fingerprint'],
        'metrics':metrics,'seconds':time.perf_counter()-start,'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
        'panel_manifest_sha256':P.I.sha256(P.OUT/'test_panel_manifest.json'),'evaluation_source_sha256':P.I.sha256(__file__),
        'artifacts':{n:P.I.sha256(dest/n) for n in ['test_embeddings.npy','test_embeddings.json','predictions_test.jsonl','query_metrics.csv','panel_query_metrics.csv','metrics.json','checkpoint_manifest.json']}}
    P.save(commit,m);del model,torchD;gc.collect();torch.cuda.empty_cache();print(f'COMPLETE {e["evaluation_id"]}: {metrics["duplicate_excluded"]["acc1"]:.6f} on3073',flush=True);return m

def main():
    P.ready();r=P.registry();states=P.read(P.OUT/'EVALUATION_STATUS.json') if (P.OUT/'EVALUATION_STATUS.json').exists() else {}
    for e in r['evaluations']:
        try:m=evaluate(e);states[e['evaluation_id']]={'status':'complete','manifest_sha256':P.I.sha256(P.OUT/'runs'/e['evaluation_id']/'evaluation_manifest.json')}
        except Exception as exc:states[e['evaluation_id']]={'status':'failed','error':repr(exc)};P.save(P.OUT/'EVALUATION_STATUS.json',states);raise
        P.save(P.OUT/'EVALUATION_STATUS.json',states)
    queries=[];perseed=[];panel=[]
    for e in r['evaluations']:
        d=P.OUT/'runs'/e['evaluation_id'];m=P.read(d/'evaluation_manifest.json');f=pd.read_csv(d/'query_metrics.csv');f['method']=e['method'];f['seed']=e['seed'];queries.append(f)
        p=pd.read_csv(d/'panel_query_metrics.csv');p['method']=e['method'];p['seed']=e['seed'];panel.append(p)
        perseed.extend({'method':e['method'],'seed':e['seed'],'population':pop,**v} for pop,v in m['metrics'].items())
    P.table('tables/test_query_metrics.csv',pd.concat(queries));P.table('tables/test_panel_query_metrics.csv',pd.concat(panel));P.table('tables/test_metrics_per_seed.csv',perseed)
    per=pd.DataFrame(perseed);agg=[]
    for (method,pop),g in per.groupby(['method','population'],sort=False):
        for metric in g.select_dtypes(include='number').columns:
            if metric=='seed':continue
            agg.append({'method':method,'population':pop,'metric':metric,'mean':float(g[metric].mean()),'sample_sd':float(g[metric].std(ddof=1)),'n_seeds':5})
    P.table('tables/test_aggregate_metrics.csv',agg);print('COMPLETE25/25 frozen test evaluations',flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main()
