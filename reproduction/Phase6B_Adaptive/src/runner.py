"""Only15 explicitly allowed registered full fits; unchanged Phase5 engine."""
import argparse,time,shutil
import torch
from threadpoolctl import threadpool_limits
import adapter as P
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--allow-training',action='store_true');args=ap.parse_args()
    if not args.allow_training:raise PermissionError('Explicit --allow-training required')
    r=P.registry();assert P.read(P.OUT/'preflight_results.json')['status']=='passed';torch.set_num_threads(1)
    status=P.read(P.OUT/'RUN_STATUS.json') if (P.OUT/'RUN_STATUS.json').exists() else {}
    for e in r['runs']:
        assert shutil.disk_usage(P.OUT).free>2*2**30,'Insufficient safety headroom'
        start=time.perf_counter()
        try:
            P.train(e);m=P.validate(P.OUT/'runs'/e['run_id'],e['config']);status[e['run_id']]={'status':'training_complete','checkpoint_sha256':m['artifacts']['final.pt'],'attempt_seconds':time.perf_counter()-start}
        except Exception as exc:status[e['run_id']]={'status':'failed','error':repr(exc)};P.save(P.OUT/'RUN_STATUS.json',status);raise
        P.save(P.OUT/'RUN_STATUS.json',status)
    print('TRAIN COMPLETE15/15',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
