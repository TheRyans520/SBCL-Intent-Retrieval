"""Explicit frozen/trained evaluation; fingerprinted FP32 embedding caches.

Full rankings are transient. New outputs never go into historical directories.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import common as C
import integrity as I
from retrieval_metrics import aligned_predictions,metrics

def evaluation_config():
    return {'train_sha256':I.sha256(C.TRAIN_CSV),'test_sha256':I.sha256(C.TEST_CSV),
        'split_sha256':I.sha256(C.CACHE/'split.json'),'model_revision':C.MODEL_REV,
        'model_assets':I.model_assets(),'max_length':C.MAXLEN,'pooling':'attention_mask_mean',
        'normalization':'L2','dtype':'float32','autocast':False,'batch_size':256,
        'round_scores_decimals':12,'tie_break':'original_training_row',
        'environment':I.environment(),'encoder_code_sha256':I.sha256(Path(C.__file__)),
        'evaluation_code_sha256':I.sha256(Path(__file__))}

def resolve_checkpoint(run_dir,checkpoint=None,frozen=False,expected_sha=None):
    if frozen:
        if checkpoint is not None:raise ValueError('Frozen and trained checkpoint are mutually exclusive')
        return C.MODEL_DIR/'model.safetensors'
    p=Path(checkpoint) if checkpoint is not None else Path(run_dir)/'final.pt'
    if not p.is_file():raise FileNotFoundError(f'Trained checkpoint missing: {p}')
    if checkpoint is None:I.validate_training(run_dir)
    elif expected_sha is None:raise ValueError('Explicit external checkpoint requires expected SHA256')
    if expected_sha is not None and I.sha256(p)!=expected_sha:raise ValueError('Checkpoint fingerprint mismatch')
    return p

def load_model(run_dir,device,checkpoint=None,frozen=False,expected_sha=None):
    p=resolve_checkpoint(run_dir,checkpoint,frozen,expected_sha)
    model,tokenizer=C.load_base_model(device)
    if not frozen:
        state=torch.load(p,map_location='cpu',weights_only=True)
        if not isinstance(state,dict) or not all(isinstance(v,torch.Tensor) for v in state.values()):raise ValueError('Expected a weights-only state_dict')
        model.load_state_dict(state,strict=True)
    model.eval();return model,tokenizer,p

def prediction_records(order,scores,qids,gold,index,rows):
    records=[]
    for k,qid in enumerate(qids):
        hits=[{'row':int(index[j]),'text':rows[index[j]]['text'],'label':rows[index[j]]['category'],
               'score':float(round(float(scores[k,j]),12))} for j in order[k,:10]]
        rr=next((1/r for r,h in enumerate(hits,1) if h['label']==gold[k]),0.)
        records.append({'query_id':int(qid),'gold':gold[k],'top1_correct':hits[0]['label']==gold[k],
                        'rr10':rr,'top10':hits})
    return records

def validate_evaluation(run_dir,checkpoint_sha=None,splits=('val','test')):
    p=Path(run_dir);meta=C.load_json(p/'evaluation_manifest.json')
    if meta.get('status')!='evaluation_complete':raise ValueError('Evaluation not committed complete')
    if meta.get('evaluation_config')!=evaluation_config():raise ValueError('Stale evaluation configuration/data/code/environment')
    if checkpoint_sha and meta['checkpoint_sha256']!=checkpoint_sha:raise ValueError('Evaluation checkpoint mismatch')
    rows=C.load_train();test=C.load_test();_,valid=C.get_split(rows)
    for name,digest in meta['artifacts'].items():
        if I.sha256(p/name)!=digest:raise ValueError(f'Evaluation artifact mismatch: {name}')
    for sp in splits:
        if sp not in meta['splits']:raise ValueError('Requested split not completed')
        gold={i:rows[i]['category'] for i in valid} if sp=='val' else {i:r['category'] for i,r in enumerate(test)}
        records=aligned_predictions(p/f'predictions_{sp}.jsonl',gold)
        if metrics(records)!=meta['results'][sp]:raise ValueError('Evaluation metrics do not match prediction evidence')
    return meta

def evaluate_run(run_dir,device,splits=('val','test'),*,checkpoint=None,frozen=False,expected_sha=None,observer=None):
    start=time.perf_counter();run_dir=I.writable(run_dir);encoding=[]
    # Validate before creating an apparent successful output directory.
    model,tokenizer,weights=load_model(run_dir,device,checkpoint,frozen,expected_sha)
    run_dir.mkdir(parents=True,exist_ok=True)
    rows=C.load_train();test=C.load_test();index,valid=C.get_split(rows)
    cached=C.load_json(C.CACHE/'split.json')
    if cached['index']!=index or cached['valid']!=valid:raise ValueError('Cached split mismatch')
    identity=I.embedding_identity(weights,index)
    identity['attention_implementation']=model.config._attn_implementation
    identity['encoder_code_sha256']=I.sha256(C.ROOT/'common.py')
    Dpath=run_dir/'index_embeddings.npy'
    if Dpath.exists():D=I.load_embeddings(Dpath,identity)
    else:
        encode_start=time.perf_counter()
        D=C.encode_texts(model,tokenizer,[rows[i]['text'] for i in index],device)
        encoding.append({'split':'index','texts':len(index),'seconds':time.perf_counter()-encode_start})
        I.save_embeddings(Dpath,D,identity,[rows[i]['category'] for i in index])
    D_t=torch.from_numpy(D).to(device);results={};artifacts={};embedding_meta=[]
    for sp in splits:
        if sp not in ('val','test'):raise ValueError('Unknown query split')
        qids=valid if sp=='val' else list(range(len(test)))
        source=rows if sp=='val' else test
        gold=[source[i]['category'] for i in qids]
        Qid=I.embedding_identity(weights,qids,sp)
        Qid.update(attention_implementation=model.config._attn_implementation,encoder_code_sha256=I.sha256(C.ROOT/'common.py'))
        if sp=='test':Qid['test_sha256']=I.sha256(C.TEST_CSV)
        qpath=run_dir/f'{sp}_embeddings.npy'
        # Validation embeddings retained for Phase3; frozen test needed for RRF.
        persist=sp=='val' or frozen
        if persist and qpath.exists():Q=I.load_embeddings(qpath,Qid)
        else:
            encode_start=time.perf_counter()
            Q=C.encode_texts(model,tokenizer,[source[i]['text'] for i in qids],device)
            encoding.append({'split':sp,'texts':len(qids),'seconds':time.perf_counter()-encode_start})
            if persist:I.save_embeddings(qpath,Q,Qid,gold)
        with torch.inference_mode():scores=(torch.from_numpy(Q).to(device)@D_t.T).float().cpu().numpy()
        order=C.rank_scores(scores,len(index))
        records=prediction_records(order,scores,qids,gold,index,rows)
        if observer is not None:observer(sp,qids,index,D,Q,scores,order,records)
        p=run_dir/f'predictions_{sp}.jsonl'
        I.atomic_write(p,lambda dest:dest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8'))
        # Re-read by ID to validate persisted evidence, not only in-memory values.
        results[sp]=metrics(aligned_predictions(p,dict(zip(qids,gold))))
        artifacts[p.name]=I.sha256(p)
        if persist:
            for path in [qpath,qpath.with_suffix('.json')]:artifacts[path.name]=I.sha256(path)
        print(f'{run_dir.name} {sp}: {results[sp]}',flush=True)
        del Q,scores,order
    for path in [Dpath,Dpath.with_suffix('.json')]:artifacts[path.name]=I.sha256(path)
    metadata={'schema_version':I.SCHEMA,'status':'evaluation_complete','checkpoint_sha256':I.sha256(weights),
              'model_revision':C.MODEL_REV,'frozen':frozen,'splits':list(splits),'results':results,
              'artifacts':artifacts,'environment':I.environment(),'source_hashes':I.source_hashes(),
              'seconds_total':time.perf_counter()-start}
    metadata['evaluation_config']=evaluation_config()
    metadata['encoding_measurements']=encoding
    I.atomic_json(run_dir/'metrics.json',{'system':run_dir.name,'results':results})
    metadata['artifacts']['metrics.json']=I.sha256(run_dir/'metrics.json')
    I.atomic_json(run_dir/'evaluation_manifest.json',metadata)
    if (run_dir/'manifest.json').exists():
        m=C.load_json(run_dir/'manifest.json');m['status']='evaluation_complete'
        m['evaluation_manifest_sha256']=I.sha256(run_dir/'evaluation_manifest.json');I.atomic_json(run_dir/'manifest.json',m)
    validate_evaluation(run_dir,metadata['checkpoint_sha256'],splits)
    return metadata

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--frozen',action='store_true')
    p.add_argument('--checkpoint');p.add_argument('--checkpoint-sha256');p.add_argument('--splits',default='val,test')
    a=p.parse_args();evaluate_run(Path(a.output),'cuda' if torch.cuda.is_available() else 'cpu',tuple(a.splits.split(',')),
        checkpoint=a.checkpoint,frozen=a.frozen,expected_sha=a.checkpoint_sha256)

if __name__=='__main__':main()
