"""Validation-only FP32 retrieval. Never calls the historical test-capable evaluator."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import phase4_shared as P
from retrieval_metrics import metrics,aligned_predictions

def evaluate(entry):
    directory=P.OUT/'runs'/entry['run_id'];manifest=P.I.validate_training(directory,entry['config'])
    weights=directory/'final.pt';digest=P.I.sha256(weights);p=directory/'validation_manifest.json'
    if p.exists():
        meta=P.read(p)
        if meta['checkpoint_sha256']!=digest or meta['status']!='validation_complete':raise ValueError('Stale validation')
        for name,h in meta['artifacts'].items():
            if P.I.sha256(directory/name)!=h:raise ValueError('Validation artifact modified')
        return meta
    start=time.perf_counter();rows,index,valid=P.data();gold=[rows[i]['category'] for i in valid]
    model,tokenizer=P.C.load_base_model('cuda');state=torch.load(weights,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True);model.eval();del state
    D=P.C.encode_texts(model,tokenizer,[rows[i]['text'] for i in index],'cuda')
    Q=P.C.encode_texts(model,tokenizer,[rows[i]['text'] for i in valid],'cuda')
    for split,ids,value,labels in [('index',index,D,[rows[i]['category'] for i in index]),('val',valid,Q,gold)]:
        identity=P.I.embedding_identity(weights,ids,split);identity['phase4_config_fingerprint']=entry['config_fingerprint']
        P.I.save_embeddings(directory/f'{split}_embeddings.npy',value,identity,labels)
    with torch.inference_mode():scores=(torch.from_numpy(Q).cuda()@torch.from_numpy(D).cuda().T).cpu().numpy()
    order=P.C.rank_scores(scores,9000);labels=np.array([rows[i]['category'] for i in index]);records=[];margins=[]
    for k,qid in enumerate(valid):
        hits=[{'row':int(index[j]),'text':rows[index[j]]['text'],'label':rows[index[j]]['category'],'score':float(round(float(scores[k,j]),12))} for j in order[k,:10]]
        rank=next((r for r,h in enumerate(hits,1) if h['label']==gold[k]),0)
        records.append({'query_id':qid,'gold':gold[k],'top1_correct':hits[0]['label']==gold[k],'rr10':1/rank if rank else 0.,'top10':hits})
        relevant=labels==gold[k];rounded=np.round(scores[k].astype(float),12)
        best_rel=rounded[relevant].max();best_nonrel=rounded[~relevant].max()
        relrow=index[int(np.flatnonzero(relevant&(rounded==best_rel))[0])];nonrow=index[int(np.flatnonzero((~relevant)&(rounded==best_nonrel))[0])]
        margin_correct=best_rel>best_nonrel or best_rel==best_nonrel and relrow<nonrow
        assert margin_correct==records[-1]['top1_correct']
        margins.append({'query_id':qid,'gold':gold[k],'correct':int(records[-1]['top1_correct']),'first_relevant_rank_at10':rank,
            'top1_row':hits[0]['row'],'top1_label':hits[0]['label'],'max_relevant':float(scores[k,relevant].max()),
            'max_nonrelevant':float(scores[k,~relevant].max()),'margin':float(scores[k,relevant].max()-scores[k,~relevant].max()),'rounded_tie':bool(best_rel==best_nonrel)})
    outfile=directory/'predictions_val.jsonl'
    P.I.atomic_write(outfile,lambda path:path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8'))
    measurements=metrics(aligned_predictions(outfile,dict(zip(valid,gold))))
    P.I.atomic_write(directory/'validation_queries.csv',lambda path:pd.DataFrame(margins).to_csv(path,index=False))
    P.save(directory/'validation_metrics.json',measurements)
    artifacts={name:P.I.sha256(directory/name) for name in ['predictions_val.jsonl','validation_queries.csv','validation_metrics.json','index_embeddings.npy','index_embeddings.json','val_embeddings.npy','val_embeddings.json']}
    meta={'status':'validation_complete','checkpoint_sha256':digest,'config_fingerprint':entry['config_fingerprint'],
        'metrics':measurements,'artifacts':artifacts,'seconds_total':time.perf_counter()-start,
        'environment':P.I.environment(),'evaluation_source_sha256':P.I.sha256(Path(__file__)),'data_boundary':'index and validation only',
        'common_phase3_panel_sha256':P.I.sha256(P.ROOT/'Phase3_Analysis/tables/m03_validation_diagnostic_tuples.csv')}
    P.save(p,meta);manifest['status']='evaluation_complete';manifest['validation_manifest_sha256']=P.I.sha256(p);P.save(directory/'manifest.json',manifest)
    print(f'COMPLETE VAL {entry["condition"]}/{entry["seed"]}: {measurements["correct"]}/1003, Acc={measurements["top1_acc"]:.6f}, MRR={measurements["mrr10"]:.6f}',flush=True)
    return meta
