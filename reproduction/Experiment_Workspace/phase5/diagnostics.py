"""CPU-only fixed-panel/geometry/snapshot diagnostics for committed runs."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import analysis_shared as A
from calibration import probabilities
P=A.P

def embeddings(directory,split,entry):
    p=directory/f'{split}_embeddings.npy';m=P.read(p.with_suffix('.json'))
    rows,index,valid=P.data();ids=index if split=='index' else valid
    identity=P.I.embedding_identity(directory/'final.pt',ids,split)
    identity['phase5_config_fingerprint']=entry['config_fingerprint']
    assert m['labels']==[rows[i]['category'] for i in ids]
    return P.I.load_embeddings(p,identity)

def tuple_snapshot(D,tuples,h,weights=(1.,1.)):
    values=[];masses=[];fractions=[];hardmasses=[]
    for start in range(0,len(tuples),1024):
        t=tuples[start:start+1024];p=np.einsum('ij,ij->i',D[t[:,0]],D[t[:,1]],dtype=float)
        n=np.einsum('ij,ikj->ik',D[t[:,0]],D[t[:,2:]],dtype=float)
        v=A.signal(p,n);mass=v['negative_probability_mass']
        z=np.column_stack([p,n])/P.C.TAU;prob=probabilities(z,*weights)
        mass=prob[:,1:].sum(1)
        v['loss']=np.logaddexp.reduce(z+np.log([1.,weights[0],weights[0],weights[1],weights[1]]),axis=1)-z[:,0]
        for k in range(4):v[f'negative_probability_{k+1}']=prob[:,k+1]
        hm=sum((v[f'negative_probability_{k+1}'] for k in range(h)),np.zeros(len(t))) if h is not None else np.full(len(t),np.nan)
        values.extend(v['loss']);masses.extend(mass);hardmasses.extend(hm);fractions.extend(hm/mass)
    masses=np.array(masses);hardmasses=np.array(hardmasses);fractions=np.array(fractions)
    return {'tuple_loss_mean':float(np.mean(values)),'negative_mass_mean':float(masses.mean()),
        'hard_count_fraction':h/4 if h is not None else None,
        'hard_mass_fraction_per_tuple_mean':float(fractions.mean()) if h is not None else None,
        'hard_mass_fraction_pooled':float(hardmasses.sum()/masses.sum()) if h is not None else None,
        'source_scope':'source positions in registered tuples; original Random has no explicit source partition',
        'snapshots_not_observed_step_gradients':True}

def run(entry,F,context,panel):
    rows,index,valid,labels,pos,y=context;directory=P.OUT/'runs'/entry['run_id'];destination=directory/'diagnostics.json'
    evalmanifest=P.read(directory/'validation_manifest.json')
    identity={'validation_manifest_sha256':P.I.sha256(directory/'validation_manifest.json'),'panel_sha256':P.I.sha256(panel),
              'frozen_index_sha256':P.I.sha256(P.ROOT/'Phase2_Verification/embeddings/frozen/index_embeddings.npy'),
              'frozen_index_metadata_sha256':P.I.sha256(P.ROOT/'Phase2_Verification/embeddings/frozen/index_embeddings.json'),
              'diagnostic_source_sha256':P.I.sha256(__file__),'analysis_helper_sha256':P.I.sha256(A.__file__),
              'phase3_geometry_source_sha256':P.I.sha256(P.ROOT/'Phase3_Analysis/src/m04_geometry.py'),
              'phase3_signal_source_sha256':P.I.sha256(P.ROOT/'Phase3_Analysis/src/shared.py')}
    if destination.exists():
        cached=P.read(destination)
        if cached['identity']!=identity:raise ValueError('Diagnostic cache identity changed')
        for name,sha in cached['artifacts'].items():assert P.I.sha256(directory/name)==sha
        return cached
    P.I.validate_training(directory,entry['config'])
    D=embeddings(directory,'index',entry);Q=embeddings(directory,'val',entry)
    g,_,_,_=A.geometry(D,y);queries=pd.read_csv(directory/'validation_queries.csv').set_index('query_id').loc[valid]
    margins=A.describe(queries.margin.to_numpy());panelrows=[];panels={};qidpos={qid:k for k,qid in enumerate(valid)}
    allpanels=pd.read_csv(panel)
    for name in ['random','lexical']:
        t=allpanels[allpanels.panel==name].set_index('query_id').loc[valid]
        assert t.gold_intent.tolist()==[rows[i]['category'] for i in valid]
        p=A.positions(t.positive_row.to_numpy(),pos);n=A.positions(t[[f'negative_{i}_row' for i in range(1,5)]].to_numpy(),pos)
        v=A.signal(np.einsum('ij,ij->i',Q,D[p],dtype=float),np.einsum('ij,ikj->ik',Q,D[n],dtype=float))
        panels[name]={k:float(v[k].mean()) for k in ['loss','positive_negative_margin','positive_similarity','mean_negative_similarity','max_negative_similarity','negative_probability_mass']}
        panelrows.extend({'query_id':qid,'panel':name,'loss':float(v['loss'][j]),'margin':float(v['positive_negative_margin'][j])} for j,qid in enumerate(valid))
    t=np.load(entry['config']['tuple_file'],allow_pickle=False)['tuples'].reshape(-1,6);t=A.positions(t,pos)
    neg=y[t[:,2:]];unique=A.distinct(neg);counts=np.zeros((77,77),dtype=np.int64)
    for k in range(4):np.add.at(counts,(y[t[:,0]],neg[:,k]),1)
    prob=counts/counts.sum(axis=1,keepdims=True);entropy=-np.sum(prob*np.log(np.maximum(prob,1e-300)),axis=1)
    diversity={'tuple_distinct_intents_mean':float(unique.mean()),'repeated_intent_tuple_fraction':float((unique<4).mean()),
               'normalized_intent_entropy_macro':float(np.mean(entropy/np.log(76))),
               'effective_intents_macro':float(np.exp(entropy).mean()),'covered_intents_macro':float(np.mean((counts>0).sum(axis=1)))}
    h=P.CONDITIONS[entry['condition']]['h'];snapshots={s:tuple_snapshot(E,t,h,entry['config']['loss_config']['weights']) for s,E in [('initial',F),('final',D)]}
    P.I.atomic_write(directory/'diagnostic_panel_queries.csv',lambda p:pd.DataFrame(panelrows).to_csv(p,index=False))
    result={'condition':entry['condition'],'seed':entry['seed'],'run_id':entry['run_id'],'identity':identity,'panels':panels,
        'geometry':g,'retrieval_margin':margins,'sampling_diversity':diversity,'snapshots':snapshots,
        'artifacts':{'diagnostic_panel_queries.csv':P.I.sha256(directory/'diagnostic_panel_queries.csv')},'validation_metrics':evalmanifest['metrics']}
    P.save(destination,result);print(f'DIAGNOSTICS {entry["condition"]}/{entry["seed"]}',flush=True);return result

def collect(registry):
    results=[]
    for e in registry['runs']:
        p=P.OUT/'runs'/e['run_id']/'diagnostics.json'
        if p.exists():results.append(P.read(p))
    perseed=[];snapshots=[]
    for r in results:
        perseed.append({'condition':r['condition'],'seed':r['seed'],**r['validation_metrics'],
            **{f'{panel}_{k}':v for panel,d in r['panels'].items() for k,v in d.items()},
            **r['geometry'],**{f'margin_{k}':v for k,v in r['retrieval_margin'].items()},**r['sampling_diversity']})
        snapshots.extend({'condition':r['condition'],'seed':r['seed'],'snapshot':s,**{k:v for k,v in d.items() if k not in ['source_scope','snapshots_not_observed_step_gradients']}} for s,d in r['snapshots'].items())
    if perseed:A.table('per_seed_metrics_diagnostics.csv',perseed);A.table('snapshot_mass_per_seed.csv',snapshots)
    return len(results)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    registry=P.registry();context=A.context();F=A.frozen();panel=P.ROOT/'Phase3_Analysis/tables/m03_validation_diagnostic_tuples.csv'
    done=set()
    while True:
        for entry in registry['runs']:
            if entry['run_id'] in done:continue
            if not (P.OUT/'runs'/entry['run_id']/'validation_manifest.json').exists():continue
            run(entry,F,context,panel);done.add(entry['run_id'])
        n=collect(registry)
        if n==15 or not args.watch:break
        time.sleep(5)
    print(f'DIAGNOSTIC MATRIX {n}/15',flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main()
