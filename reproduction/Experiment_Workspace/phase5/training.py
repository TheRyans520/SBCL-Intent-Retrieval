"""Phase5 fixed-tuples engine; online diagnostics from the optimized forward only."""
from collections import Counter,defaultdict
import gc
import time
import numpy as np
import torch
import pandas as pd
import phase5_shared as P
from losses import forward_loss,Online

def groups(epoch_array):
    return [(int(r[0]),int(r[1]),list(map(int,r[2:]))) for r in epoch_array]

def train(entry,benchmark=False):
    config=entry['config'];directory=P.OUT/'runs'/entry['run_id']
    if not benchmark:
        manifest=P.I.initialize_run(directory,config,entry['run_id'])
        if manifest['status'] in ['training_complete','evaluation_complete']:
            return P.I.validate_training(directory,config)
    rows,index,valid=P.data();tuples=np.load(config['tuple_file'],allow_pickle=False)['tuples']
    if P.I.sha256(config['tuple_file'])!=config['tuple_file_sha256']:raise ValueError('Tuple cache changed')
    assert tuples.shape==(2,9000,6)
    model,tokenizer=P.C.load_base_model('cuda')
    initial_sha=P.state_digest(model.state_dict());assert initial_sha==config['initial_model_state_sha256']
    torch.manual_seed(config['torch_seed'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=P.C.LR)
    losses=[];counts=defaultdict(Counter);updates=0;start_epoch=0;prior=0.;online_records=[]
    if not benchmark:
        checkpoint=directory/'resume.pt'
        if checkpoint.exists():
            state=P.I.load_resume(checkpoint,model,optimizer,config,9000)
            start_epoch=state['next_epoch'];updates=state['updates'];losses=state['losses'];prior=state['seconds_total']
            counts=defaultdict(Counter,{k:Counter(v) for k,v in state['negative_intent_counts'].items()})
            online_records=state['online_records'];assert len(online_records)==updates
        elif (directory/'final.pt').exists():raise ValueError('Uncommitted final checkpoint; inspect failure before rerun')
        manifest['status']='training';P.save(directory/'manifest.json',manifest)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();durations=[]
    for epoch in range(start_epoch,2):
        batch_tuples=groups(tuples[epoch]);model.train()
        for a,p,negs in batch_tuples:
            for n in negs:counts[rows[a]['category']][rows[n]['category']]+=1
        for b in range(563):
            current=batch_tuples[b*16:(b+1)*16];micros=[current[k:k+4] for k in range(0,len(current),4)]
            before=time.perf_counter()
            online=Online(config['loss_config']['weights'])
            def loss_fn(micro):
                with torch.autocast('cuda',dtype=torch.bfloat16):return forward_loss(model,tokenizer,rows,micro,'cuda',config['loss_config']['weights'],online)
            value=P.T.accumulated_step(model,optimizer,micros,loss_fn)
            torch.cuda.synchronize();durations.append(time.perf_counter()-before);updates+=1;losses.append(value)
            online_records.append(online.finish(updates,value))
            if updates%100==0:print(f'{entry["condition"]} s{entry["seed"]} update {updates}/1126 loss={np.mean(losses[-100:]):.5f}',flush=True)
            if benchmark and updates==25:
                return {'steps':25,'warmup_steps':5,'mean_update_seconds':float(np.mean(durations[5:])),
                    'seconds_total':time.perf_counter()-start,'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
                    'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30,'temporary_only':True,'final_checkpoint_published':False}
        if not benchmark:
            savedcounts={k:dict(v) for k,v in counts.items()}
            P.I.validate_progress(updates,losses,epoch+1,9000,savedcounts)
            P.I.save_resume(directory/'resume.pt',model,optimizer,config,{'next_epoch':epoch+1,'updates':updates,
                'losses':losses,'negative_intent_counts':savedcounts,'seconds_total':prior+time.perf_counter()-start,'online_records':online_records})
            P.save(directory/'progress.json',{'epoch_completed':epoch+1,'updates':updates,'expected_updates':1126,'utc':P.now()})
    torch.cuda.synchronize();seconds=prior+time.perf_counter()-start
    log={'arm':entry['condition'],'seed':entry['seed'],'torch_seed':config['torch_seed'],'updates':updates,'expected_updates':1126,
        'losses':losses,'negative_intent_counts':{k:dict(v) for k,v in counts.items()},'seconds_total':seconds,
        'mean_update_seconds_after_warmup':float(np.mean(durations[5:])) if len(durations)>5 else None,
        'peak_memory_allocated_gb':torch.cuda.max_memory_allocated()/2**30,'peak_memory_reserved_gb':torch.cuda.max_memory_reserved()/2**30,
        'torch':str(torch.__version__),'validation_only':True,'tuple_content_sha256':entry['tuple_content_sha256'],
        'initial_model_state_sha256':initial_sha,'online_records':len(online_records)}
    P.I.validate_progress(updates,losses,2,9000,log['negative_intent_counts'])
    if updates!=1126:raise ValueError('Fixed budget not completed')
    assert len(online_records)==1126 and sum(x['anchors'] for x in online_records)==18000
    assert [x['update'] for x in online_records]==list(range(1,1127))
    assert all(np.isfinite(v) for r in online_records for v in r.values())
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('Nonfinite final weights')
    P.I.atomic_torch(directory/'final.pt',model.state_dict())
    P.save(directory/'training_log.json',log);P.save(directory/'final_metadata.json',{'schema_version':P.I.SCHEMA,'config':config,'updates':updates})
    P.I.atomic_write(directory/'online_metrics.csv',lambda p:pd.DataFrame(online_records).to_csv(p,index=False))
    manifest['artifacts']={name:P.I.sha256(directory/name) for name in ['final.pt','training_log.json','final_metadata.json','online_metrics.csv']}
    manifest['status']='training_complete';P.save(directory/'manifest.json',manifest)
    P.I.validate_training(directory,config)
    print(f'COMPLETE TRAIN {entry["condition"]}/{entry["seed"]}: {updates} updates, {seconds:.2f}s',flush=True)
    del model,optimizer;gc.collect();torch.cuda.empty_cache()
    return manifest
