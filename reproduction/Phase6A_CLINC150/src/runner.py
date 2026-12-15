"""Only explicitly allowed registered training; resume uses the audited engine."""
import argparse,shutil,time,traceback
from threadpoolctl import threadpool_limits
import torch
import adapter as P

def main():
    p=argparse.ArgumentParser();p.add_argument('--allow-training',action='store_true');p.add_argument('--run-id');args=p.parse_args()
    if not args.allow_training:raise PermissionError('Explicit --allow-training is required')
    r=P.registry();assert P.read(P.OUT/'preflight_results.json')['status']=='passed'
    assert shutil.disk_usage(P.OUT).free>3*2**30,'Insufficient safety headroom; preserve artifacts and inspect'
    P.training_guard();torch.set_num_threads(1);status=P.read(P.OUT/'RUN_STATUS.json') if (P.OUT/'RUN_STATUS.json').exists() else {}
    for e in r['runs']:
        if args.run_id and e['run_id']!=args.run_id:continue
        start=time.perf_counter();P.Online.active_h={'random':0,'lexical':4}.get(e['condition'],2)
        try:
            P.train(e);m=P.I.validate_training(P.OUT/'runs'/e['run_id'],e['config'])
            status[e['run_id']]={'status':'training_complete','checkpoint_sha256':m['artifacts']['final.pt'],'attempt_seconds':time.perf_counter()-start}
        except Exception as exc:
            status[e['run_id']]={'status':'failed','error':repr(exc),'utc':P.now()};P.save(P.OUT/'RUN_STATUS.json',status);raise
        P.save(P.OUT/'RUN_STATUS.json',status)
    print('TRAINING STATUS',sum(x['status']=='training_complete' for x in status.values()),'/25',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
