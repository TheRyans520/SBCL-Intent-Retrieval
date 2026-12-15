"""Explicit experiment namespace, validated completion, no existence-only skips."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
import uuid
import torch
import common as C
import integrity as I
import train as T
import evaluate as E

def eval_if_needed(directory,device,*,frozen=False):
    checkpoint=E.resolve_checkpoint(directory,frozen=frozen)
    if (directory/'evaluation_manifest.json').exists():
        return E.validate_evaluation(directory,I.sha256(checkpoint))
    return E.evaluate_run(directory,device,frozen=frozen)

def run_stage(stage,experiment_id,allow_training=False,cache_root=None):
    if cache_root is not None:C.CACHE=Path(cache_root).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',experiment_id):raise ValueError('Invalid experiment identifier')
    root=I.writable(C.RUNS/experiment_id);root.mkdir(parents=True,exist_ok=True)
    manifest_path=root/'experiment_manifest.json'
    if manifest_path.exists():m=C.load_json(manifest_path)
    else:
        m={'schema_version':I.SCHEMA,'experiment_id':experiment_id,'status':'initialized','stages':{},'protocol':'original_v1','run_registry':{}}
        I.atomic_json(manifest_path,m)
    if m.get('experiment_id')!=experiment_id or m.get('schema_version')!=I.SCHEMA:raise ValueError('Experiment manifest mismatch')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    try:
        if stage=='frozen':eval_if_needed(root/'frozen',device,frozen=True)
        elif stage in ('primary','mixed'):
            if not allow_training:raise PermissionError('Full training requires an explicit --allow-training invocation in an authorized phase')
            for seed in C.SEEDS:
                for arm in (['random','lexical'] if stage=='primary' else ['mixed']):
                    name=f'{arm}_s{seed}';directory=root/name
                    T.run_training(arm,seed,device,directory)
                    valid=I.validate_training(directory,I.protocol(arm,seed))
                    m['run_registry'][name]={'run_id':valid['run_id'],'config_fingerprint':valid['config_fingerprint']}
                    eval_if_needed(directory,device)
                    if torch.cuda.is_available():torch.cuda.empty_cache()
        elif stage=='stats':
            for name in ['frozen']+[f'{a}_s{s}' for a in C.ARMS for s in C.SEEDS]:
                if name!='frozen':
                    arm,seed=name.split('_s');I.validate_training(root/name,I.protocol(arm,int(seed)))
                checkpoint=E.resolve_checkpoint(root/name,frozen=name=='frozen')
                E.validate_evaluation(root/name,I.sha256(checkpoint))
            subprocess.run([sys.executable,'-B',str(C.ROOT/'stats.py'),'--runs-root',str(root),'--output',str(root/'analysis')],check=True)
        else:raise ValueError('Unknown stage')
        m['stages'][stage]={'status':'complete'};m['status']='stage_complete'
    except Exception as exc:
        m['stages'][stage]={'status':'failed','error':repr(exc)};m['status']='failed'
        I.atomic_json(manifest_path,m);raise
    I.atomic_json(manifest_path,m);return root

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['frozen','primary','mixed','stats'])
    p.add_argument('--experiment-id',default=None);p.add_argument('--allow-training',action='store_true')
    p.add_argument('--cache-root',type=Path)
    a=p.parse_args();identifier=a.experiment_id or uuid.uuid4().hex
    print(f'Experiment ID: {identifier}',flush=True);run_stage(a.stage,identifier,a.allow_training,a.cache_root)

if __name__=='__main__':main()
