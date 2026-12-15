"""No import-time execution; explicit training gate and experiment namespace."""
import argparse
import uuid
import run_all
import report
import common as C
import integrity as I

def main():
    p=argparse.ArgumentParser();p.add_argument('--experiment-id');p.add_argument('--allow-training',action='store_true')
    a=p.parse_args()
    if not a.allow_training:raise PermissionError('Full pipeline includes training; explicit authorization and --allow-training required')
    identifier=a.experiment_id or uuid.uuid4().hex
    for stage in ['frozen','primary','mixed','stats']:root=run_all.run_stage(stage,identifier,True)
    report.write_report(root/'analysis/results.json',root/'analysis/report.md')
    m=C.load_json(root/'experiment_manifest.json');m['status']='complete';I.atomic_json(root/'experiment_manifest.json',m)

if __name__=='__main__':main()
