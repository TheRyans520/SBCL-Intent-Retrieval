"""Nested partial permutations; h4 preserves the original lexical sample sequence."""
import random
import numpy as np
import phase4_shared as P

def epoch_doses(rows,index,cache,seed,epoch):
    hard_rng=P.C.rng_negative(seed,'lexical',epoch)
    restricted_rng=random.Random(seed+3_000_000+epoch)
    result={h:[] for h in range(5)}
    for a in cache['orders'][epoch]:
        pool=cache['pools'][str(a)];banned=set(cache['copies'].get(cache['norm'][a],[]))
        hard=P.T.draw_negatives('lexical',hard_rng,pool,cache['other_rows'][cache['cat'][a]],banned)
        restricted=P.T.draw_uniform(restricted_rng,cache['other_rows'][cache['cat'][a]],banned|set(pool),4)
        for h in range(5):result[h].append([a,cache['positives'][str(a)],*hard[:h],*restricted[:4-h]])
    return {h:np.array(v,dtype=np.int32) for h,v in result.items()}

def all_seed(seed):
    rows,cache=P.T.load_cache(seed);index,_=P.C.get_split(rows)
    result={f'h{h}':[] for h in range(5)};result['original']=[];checks=[]
    for epoch in range(2):
        doses=epoch_doses(rows,index,cache,seed,epoch)
        for h,v in doses.items():
            for a,p,*neg in v:
                assert len(set(neg))==4 and cache['cat'][p]==cache['cat'][a] and cache['norm'][p]!=cache['norm'][a]
                assert all(cache['cat'][n]!=cache['cat'][a] and cache['norm'][n]!=cache['norm'][a] for n in neg)
                pool=set(cache['pools'][str(a)]);assert sum(n in pool for n in neg)==h
            result[f'h{h}'].append(v)
        for original_arm,key in [('random','original'),('lexical','h4')]:
            tuples,_=P.T.build_epoch_tuples(rows,index,seed,original_arm,epoch,cache)
            reference=np.array([[a,p,*n] for a,p,n in tuples],dtype=np.int32)
            if key=='original':result[key].append(reference)
            else:assert np.array_equal(reference,doses[4])
            checks.append({'seed':seed,'epoch':epoch,'arm':original_arm,'exact_original_tuple_sequence':True})
        # Every dose uses exactly the same anchors, positives and nested sources.
        for h in range(5):
            assert np.array_equal(doses[h][:,:2],doses[4][:,:2])
            assert np.array_equal(doses[h][:,2:2+h],doses[4][:,2:2+h])
            assert np.array_equal(doses[h][:,2+h:],doses[0][:,2:6-h])
    return {k:np.stack(v) for k,v in result.items()},checks
