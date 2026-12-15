"""Targeted new Vanilla versus Phase4 Hard50 reconciliation; no historical re-audit."""
import numpy as np
import torch
import phase5_shared as P

def compare(entry):
    assert entry['condition']=='vanilla';new=P.OUT/'runs'/entry['run_id'];old=P.P4/'runs'/entry['phase4_hard50_run_id']
    a=torch.load(new/'final.pt',map_location='cpu',weights_only=True);b=torch.load(old/'final.pt',map_location='cpu',weights_only=True)
    same=all(torch.equal(a[k],b[k]) for k in a);maxdiff=max(float((a[k]-b[k]).abs().max()) for k in a)
    lossnew=np.array(P.read(new/'training_log.json')['losses']);lossold=np.array(P.read(old/'training_log.json')['losses'])
    maxloss=float(np.max(np.abs(lossnew-lossold)));prednew=[__import__('json').loads(l) for l in (new/'predictions_val.jsonl').read_text(encoding='utf-8').splitlines()]
    predold=[__import__('json').loads(l) for l in (old/'predictions_val.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['query_id'] for r in prednew]==[r['query_id'] for r in predold]
    correctness=sum(a['top1_correct']!=b['top1_correct'] for a,b in zip(prednew,predold))
    top10=sum([x['row'] for x in a['top10']]!=[x['row'] for x in b['top10']] for a,b in zip(prednew,predold))
    result={'seed':entry['seed'],'phase5_run_id':entry['run_id'],'phase4_run_id':entry['phase4_hard50_run_id'],
        'tuple_sha256_exact':entry['tuple_content_sha256']==P.read(old/'training_log.json')['tuple_content_sha256'],
        'all_final_tensors_exact':same,'max_abs_parameter_difference':maxdiff,'all_losses_exact':bool(np.array_equal(lossnew,lossold)),
        'max_abs_loss_difference':maxloss,'query_correctness_changes':correctness,'query_top10_id_changes':top10,
        'validation_metrics_exact':P.read(new/'validation_metrics.json')==P.read(old/'validation_metrics.json'),
        'material_discrepancy':bool(correctness or top10 or maxloss>1e-5 or maxdiff>1e-5),
        'note':'Serialized checkpoint file SHA may differ because container metadata/temporary names differ; compare canonical tensors.'}
    del a,b;P.save(new/'phase4_reproduction.json',result);return result

def main():
    result=[compare(e) for e in P.registry()['runs'] if e['condition']=='vanilla' and (P.OUT/'runs'/e['run_id']/'validation_manifest.json').exists()]
    P.save(P.OUT/'vanilla_phase4_reproduction.json',result);print(result,flush=True)
    if any(r['material_discrepancy'] for r in result):raise RuntimeError('Material Vanilla reproduction discrepancy: inspect before continuing')

if __name__=='__main__':main()
