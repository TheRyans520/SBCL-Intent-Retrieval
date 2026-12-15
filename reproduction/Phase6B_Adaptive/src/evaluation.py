"""Reuse Phase5 validation, unweighted panels and native384D geometry unchanged."""
import json,time,types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import adapter as P
from retrieval_metrics import metrics,aligned_predictions
from adaptive import log_weights
_ev={'P':P,'np':np,'pd':pd,'torch':torch,'time':time,'json':json,'Path':Path,'metrics':metrics,'aligned_predictions':aligned_predictions,'__file__':str(P.WORK/'phase5/evaluation.py')}
P.reuse(P.WORK/'phase5/evaluation.py',['evaluate'],_ev,rename=True);evaluate=_ev['evaluate']
_helpers={'np':np};P.reuse(P.ROOT/'Phase3_Analysis/src/shared.py',['signal','describe'],_helpers);P.reuse(P.ROOT/'Phase3_Analysis/src/m04_geometry.py',['geometry'],_helpers)
P.reuse(P.WORK/'phase5/analysis_shared.py',['positions','distinct'],_helpers)
A=types.SimpleNamespace(P=P,__file__=__file__,table=P.table,**{n:_helpers[n] for n in ['signal','describe','geometry','positions','distinct']})

def tuple_snapshot(D,tuples,h,weights):
    masses=[];hard=[];fractions=[];losses=[];residual=[]
    for first in range(0,len(tuples),1024):
        t=tuples[first:first+1024];p=np.einsum('ij,ij->i',D[t[:,0]],D[t[:,1]],dtype=float);n=np.einsum('ij,ikj->ik',D[t[:,0]],D[t[:,2:]],dtype=float);z=torch.from_numpy(np.column_stack([p,n]).astype(np.float32)/.05)
        with torch.inference_mode():
            lw=log_weights(z,weights);prob=(z+lw).softmax(1);m=prob[:,1:].sum(1);hm=prob[:,1:3].sum(1);loss=torch.logsumexp(z+lw,1)-z[:,0]
        masses.extend(m.tolist());hard.extend(hm.tolist());fractions.extend((hm/m).tolist());losses.extend(loss.tolist())
    return {'tuple_loss_mean':float(np.mean(losses)),'negative_mass_mean':float(np.mean(masses)),'hard_count_fraction':.5,'hard_mass_fraction_per_tuple_mean':float(np.mean(fractions)),'hard_mass_fraction_pooled':float(np.sum(hard)/np.sum(masses)),'source_scope':'Counterfactual dynamicrule on fixedFrozen/final FP32embedding snapshots; not observed optimizerforwards or parametergradients','snapshots_not_observed_step_gradients':True}

_diag={'P':P,'A':A,'np':np,'pd':pd,'torch':torch,'time':time,'__file__':str(P.WORK/'phase5/diagnostics.py'),'tuple_snapshot':tuple_snapshot}
P.reuse(P.WORK/'phase5/diagnostics.py',['embeddings','run','collect'],_diag,rename=True)

def main():
    r=P.registry();rows,index,valid=P.data();labels=sorted({x['category'] for x in rows});lid={l:i for i,l in enumerate(labels)};pos={a:k for k,a in enumerate(index)};y=np.array([lid[rows[a]['category']] for a in index]);context=(rows,index,valid,labels,pos,y)
    frozen=P.ROOT/'Phase2_Verification/embeddings/frozen/index_embeddings.npy';side=P.read(frozen.with_suffix('.json'));assert P.I.sha256(frozen)==side['sha256'] and side['identity']['index_ids']==index;F=np.load(frozen,allow_pickle=False)
    for e in r['runs']:
        P.validate(P.OUT/'runs'/e['run_id'],e['config']);evaluate(e);_diag['run'](e,F,context,P.ROOT/'Phase3_Analysis/tables/m03_validation_diagnostic_tuples.csv')
    assert _diag['collect'](r)==15
    P.save(P.OUT/'EVALUATION_STATUS.json',{'status':'complete','validation_models':15,'official_test_evaluations':0,'evaluation_source_sha256':P.I.sha256(__file__),'reuse':'OriginalPhase5FP32ranking/metrics/unweightedpanels/nativegeometry, onlycacheidentitylabel renamed tophase6b; dynamic snapshots supplied','utc':P.now()})

if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main()
