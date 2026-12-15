"""Inspect provided tuple inputs and external dataset identity; never trains a model."""
from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sbcl.core import ROOT,entries,sha,modules

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-key',required=True);ap.add_argument('--train-csv');a=ap.parse_args();q=entries()[a.run_key];ti=json.loads((ROOT/'configs/tuple_index.json').read_text())[a.run_key]
    import numpy as np
    p=ROOT/ti['path'];assert sha(p)==ti['sha256'];arr=np.load(p,allow_pickle=False)['tuples'];cfg=q['parameters'];n=15000 if q['cohort'] in ['Phase6A_CLINC150','Phase7B_CLINC_MPNet'] else 9000;assert arr.shape==(2,n,6)
    digest=__import__('hashlib').sha256(np.asarray(arr,dtype='<i4').tobytes()).hexdigest()
    if ti.get('content_sha256'):assert digest==ti['content_sha256']
    if a.train_csv:
        assert sha(a.train_csv)==cfg['train_sha256'];c,_=modules();rows=c.load_csv(Path(a.train_csv));norm=[c.pilot.normalize(r['text']) for r in rows];cat=[r['category'] for r in rows]
        for a0,p0,*neg in arr.reshape(-1,6):
            assert cat[a0]==cat[p0] and norm[a0]!=norm[p0] and len(set(neg))==4
            assert all(cat[j]!=cat[a0] and norm[j]!=norm[a0] for j in neg)
    print(json.dumps({'run_key':a.run_key,'tuple_shape':list(arr.shape),'file_sha256':ti['sha256'],'content_sha256':digest,'external_train_checked':bool(a.train_csv)}))
if __name__=='__main__':main()
