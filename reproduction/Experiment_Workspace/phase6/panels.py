"""Frozen Phase3 panel procedure, pure helpers reused without old test-denial hooks."""
from collections import Counter
import math
import random
import numpy as np
from scipy import sparse
import shared6 as P

def fitted_lexical(rows,index):
    bags=[P.C.pilot.features(rows[i]['text']) for i in index];df=Counter()
    for bag in bags:df.update(bag.keys())
    terms={t:k for k,t in enumerate(sorted(df))};idf={t:1+math.log((1+len(index))/(1+v)) for t,v in df.items()}
    data=[];cols=[];ptr=[0]
    for bag in bags:
        weights={t:c*idf[t] for t,c in bag.items()};norm=math.sqrt(sum(v*v for v in weights.values()))
        for t,w in weights.items():cols.append(terms[t]);data.append(w/norm)
        ptr.append(len(data))
    X=sparse.csr_matrix((data,cols,ptr),shape=(len(index),len(terms)),dtype=np.float64)
    return X,terms,idf

def query_vector(text,terms,idf):
    bag=P.C.pilot.features(text);v={t:c*idf[t] for t,c in bag.items() if t in idf};norm=math.sqrt(sum(x*x for x in v.values()))
    return sparse.csr_matrix(([w/norm for w in v.values()],[terms[t] for t in v],[0,len(v)]),shape=(1,len(terms))) if norm else sparse.csr_matrix((1,len(terms)))

def construct(anchors,ids,rows,index):
    X,terms,idf=fitted_lexical(rows,index);norms=np.array([P.C.pilot.normalize(rows[i]['text']) for i in index]);labels=np.array([rows[i]['category'] for i in index]);panels=[];tf=[]
    assert index==sorted(index)
    rngp=random.Random(760704);rngr=random.Random(760705);rngh=random.Random(760706)
    for q,qid in zip(anchors,ids):
        norm=P.C.pilot.normalize(q['text']);eligible=np.flatnonzero((labels!=q['category'])&(norms!=norm)).tolist();same=np.flatnonzero((labels==q['category'])&(norms!=norm)).tolist()
        positive=rngp.choice(same);score=(query_vector(q['text'],terms,idf)@X.T).toarray().ravel()
        ranked=sorted(eligible,key=lambda j:(-round(float(score[j]),12),index[j]))[:20]
        for name,negs in [('random',rngr.sample(eligible,4)),('lexical',rngh.sample(ranked,4))]:
            assert len(set(negs))==4 and all(labels[n]!=q['category'] and norms[n]!=norm for n in negs)
            panels.append({'query_id':int(qid),'gold_intent':q['category'],'panel':name,'positive_row':index[positive],**{f'negative_{k+1}_row':index[n] for k,n in enumerate(negs)}})
        best=int(np.argmax(np.round(score,12)));tf.append({'query_id':int(qid),'tfidf_correct':bool(labels[best]==q['category']),'tfidf_top1_row':index[best],'tfidf_top1_label':str(labels[best])})
    return P.pd.DataFrame(panels),P.pd.DataFrame(tf)

def verify_validation_definition():
    rows,index,valid=P.train_data();made,_=construct([rows[i] for i in valid],valid,rows,index)
    original=P.pd.read_csv(P.ROOT/'Phase3_Analysis/tables/m03_validation_diagnostic_tuples.csv')
    assert made.to_dict('records')==original.to_dict('records');return True

def main():
    P.ready();assert verify_validation_definition();rows,index,valid=P.train_data();test=P.test_data()
    normindex={P.C.pilot.normalize(rows[i]['text']) for i in index};overlap=[i for i,q in enumerate(test) if P.C.pilot.normalize(q['text']) in normindex]
    assert len(overlap)==7;keep=[i for i in range(3080) if i not in overlap]
    P.save(P.OUT/'test_population.json',{'all_query_ids':list(range(3080)),'overlap_query_ids':overlap,'duplicate_excluded_query_ids':keep,'normalization':'unchanged original pilot.normalize, exclude whole query if normalized text is in index','index_ids_sha256':P.I.fingerprint(index)})
    panels,tf=construct(test,list(range(3080)),rows,index)
    P.table('tables/test_diagnostic_tuples.csv',panels);P.table('tables/tfidf_test_subsets.csv',tf)
    P.save(P.OUT/'test_panel_manifest.json',{'phase3_validation_tuples_reconstructed_exact':True,'queries':3080,'panel_rows':len(panels),
        'positive_rng':760704,'random_rng':760705,'lexical_rng':760706,'panel_sha256':P.I.sha256(P.OUT/'tables/test_diagnostic_tuples.csv'),
        'tfidf_subset_sha256':P.I.sha256(P.OUT/'tables/tfidf_test_subsets.csv'),'source_sha256':P.I.sha256(__file__),'utc_before_encoder_diagnostics':P.now()})
    print(f'Fixed panels:6160 rows; main3073; overlaps={overlap}',flush=True)
if __name__=='__main__':main()
