"""Resumable sequential execution of exactly the locked Phase5 matrix."""
import argparse
import gc
import shutil
import time
import traceback
import torch
import phase5_shared as P
from training import train
from evaluation import evaluate

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['benchmark','first','remaining','all'],required=True)
    parser.add_argument('--allow-training',action='store_true');a=parser.parse_args()
    if a.mode!='benchmark' and not a.allow_training:parser.error('Full registered training requires --allow-training')
    registry=P.registry();entries=registry['runs']
    if a.mode=='benchmark':
        result=train(entries[0],benchmark=True);P.save(P.OUT/'benchmark.json',result);print(result,flush=True);return
    if a.mode=='first':entries=entries[:1]
    elif a.mode=='remaining':entries=entries[1:]
    states=P.read(P.OUT/'RUN_STATUS.json') if (P.OUT/'RUN_STATUS.json').exists() else {}
    for entry in entries:
        P.registry() # Locks checked before each new model, not only process startup.
        key=entry['run_id'];attempts=(P.OUT/'attempts'/key);attempts.mkdir(parents=True,exist_ok=True)
        attempt=attempts/f'{time.time_ns()}.json';start=time.perf_counter()
        record={'run_id':key,'condition':entry['condition'],'seed':entry['seed'],'start_utc':P.now(),'status':'running'}
        P.save(attempt,record);states[key]=record;P.save(P.OUT/'RUN_STATUS.json',states)
        try:
            train(entry);evaluation=evaluate(entry)
            record.update(status='complete',end_utc=P.now(),attempt_seconds=time.perf_counter()-start,validation_metrics=evaluation['metrics'])
            P.save(attempt,record);states[key]=record;P.save(P.OUT/'RUN_STATUS.json',states)
            complete=sum(s['status']=='complete' for s in states.values())
            log=P.read(P.OUT/'runs'/key/'training_log.json')
            estimate={'completed_models':complete,'planned_models':15,'last_training_seconds':log['seconds_total'],
                'last_evaluation_seconds':evaluation['seconds_total'],'free_disk_bytes':shutil.disk_usage(P.ROOT).free,
                'estimated_remaining_seconds_from_last_full_run':(15-complete)*(log['seconds_total']+evaluation['seconds_total']),
                'estimated_total_checkpoint_resume_embedding_bytes':15*(P.OUT/'runs'/key/'final.pt').stat().st_size*4+15*15_400_000,
                'estimate_not_guarantee':True}
            P.save(P.OUT/'runtime_estimate.json',estimate)
            print(f'MATRIX {complete}/15 complete; remaining estimate {estimate["estimated_remaining_seconds_from_last_full_run"]/60:.1f} min',flush=True)
        except Exception as exc:
            record.update(status='failed',end_utc=P.now(),attempt_seconds=time.perf_counter()-start,error=repr(exc),traceback=traceback.format_exc())
            P.save(attempt,record);states[key]=record;P.save(P.OUT/'RUN_STATUS.json',states)
            raise
        gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
