"""FP32 full-index retrieval with the original pooling, ranking and metric functions."""
from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sbcl.core import ROOT,ORIGINAL,select,modules,sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--train-csv',required=True);ap.add_argument('--query-csv',required=True);ap.add_argument('--model-dir',required=True);ap.add_argument('--checkpoint');ap.add_argument('--dataset',choices=['Banking77','CLINC150'],required=True);ap.add_argument('--split',choices=['val','test'],required=True);ap.add_argument('--output',required=True);ap.add_argument('--allow-inference',action='store_true');a=ap.parse_args()
    if not a.allow_inference:ap.error('--allow-inference required')
    import numpy as np
    import torch,math
    from transformers import AutoModel,AutoTokenizer
    c,_=modules();rows=c.load_csv(Path(a.train_csv));query=c.load_csv(Path(a.query_csv));index,valid=c.pilot.split_rows(rows) if a.dataset=='Banking77' else (list(range(len(rows))),[])
    if a.dataset=='Banking77' and a.split=='val':query=[rows[i] for i in valid];ids=valid
    else:ids=list(range(len(query)))
    tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True);model=AutoModel.from_pretrained(a.model_dir,local_files_only=True,use_safetensors=True).cuda()
    if a.checkpoint:model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),strict=True)
    d=c.encode_texts(model,tok,[rows[i]['text'] for i in index],'cuda');q=c.encode_texts(model,tok,[r['text'] for r in query],'cuda');td=torch.from_numpy(d).cuda();records=[]
    labels=[rows[i]['category'] for i in index];norms={c.pilot.normalize(rows[i]['text']) for i in index}
    with torch.inference_mode():
        for first in range(0,len(query),128):
            scores=(torch.from_numpy(q[first:first+128]).cuda()@td.T).cpu().numpy();order=c.rank_scores(scores,len(index))
            for j,ranked in enumerate(order):
                i=first+j;records.append({'query_id':ids[i],'gold':query[i]['category'],'top10':[{'row':int(index[k]),'label':labels[k]} for k in ranked[:10]],'overlap':c.pilot.normalize(query[i]['text']) in norms})
    ns=select(ORIGINAL/'Experiment_Workspace/experiment/retrieval_metrics.py',['metrics'],dict(math=math));primary=[r for r in records if not r['overlap']]
    result={'complete':ns['metrics'](records),'duplicate_excluded':ns['metrics'](primary),'train_sha256':sha(a.train_csv),'query_sha256':sha(a.query_csv),'checkpoint_sha256':sha(a.checkpoint) if a.checkpoint else 'frozen','evaluation':'FP32; mask-mean/L2; maxlen64; stable round12 full-index ranking','scope':'core retrieval; local-panel diagnostics are preserved in reproduction/ and data/'}
    target=Path(a.output);target.mkdir(parents=True,exist_ok=True);(target/'metrics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (target/'predictions_top10.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
if __name__=='__main__':main()
