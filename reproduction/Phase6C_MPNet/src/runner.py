"""Registered25fits, with first full run benchmark retained as a scientific fit."""
import argparse,shutil,time
import torch
from threadpoolctl import threadpool_limits
import adapter as P
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--allow-training',action='store_true');ap.add_argument('--first-only',action='store_true');args=ap.parse_args()
    if not args.allow_training:raise PermissionError('Explicit --allow-training required')
    r=P.registry();assert P.read(P.OUT/'preflight_results.json')['status']=='passed';torch.set_num_threads(1);P.no_evaluation_guard();status=P.read(P.OUT/'RUN_STATUS.json') if (P.OUT/'RUN_STATUS.json').exists() else {}
    for e in r['runs'][:1] if args.first_only else r['runs']:
        if e['run_id'] in status and status[e['run_id']]['status']=='training_complete':P.validate(e);continue
        assert shutil.disk_usage(P.ASSETS).free>4*2**30,'Resource headroom exhausted; no silent protocol change'
        start=time.perf_counter();P.Online.active_h={'random':0,'lexical':4}.get(e['condition'],2)
        try:
            P.train(e);m=P.validate(e);elapsed=time.perf_counter()-start;status[e['run_id']]={'status':'training_complete','checkpoint_sha256':m['artifacts']['final.pt'],'attempt_seconds':elapsed}
            if e==r['runs'][0]:
                log=P.read(P.RUNS/e['run_id']/'training_log.json');P.save(P.OUT/'FIRST_FULL_RUN_BENCHMARK.json',{'run_id':e['run_id'],'retained_registered_fit':True,'training_seconds':log['seconds_total'],'attempt_seconds':elapsed,'peak_allocated_GiB':log['peak_memory_allocated_gb'],'peak_reserved_GiB':log['peak_memory_reserved_gb'],'projected25training_minutes':log['seconds_total']*25/60,'C_free_bytes':shutil.disk_usage(P.ASSETS).free,'gpu_total_GiB':torch.cuda.get_device_properties(0).total_memory/2**30})
        except Exception as exc:status[e['run_id']]={'status':'failed','error':repr(exc)};P.save(P.OUT/'RUN_STATUS.json',status);raise
        P.save(P.OUT/'RUN_STATUS.json',status)
    print('TRAINCOMMITTED',sum(x['status']=='training_complete' for x in status.values()),'/25',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
