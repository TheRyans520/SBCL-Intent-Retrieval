"""Evidence-based metric summary. No hard-coded environment/sanity success claims."""
import argparse
from pathlib import Path
import common as C
import integrity as I

def write_report(results,output):
    r=C.load_json(results);p=r['primary_lexical_minus_random'];e=r['overlap_excluded']
    lines=['# Retrieval evidence summary','',f"Source: {results}",
        f"Evidence provenance: {r.get('evidence',{'status':'legacy artifact; see independent audit'})}",'',
        f"Lexical-random: {p['mean_diff_pp']:.9f} pp; seed SD {p['sample_sd_pp']:.9f} pp.",
        f"Query paired randomization p={p['randomization_p']:.15f}; bootstrap CI {p['bootstrap_ci95_pp']} pp.",
        f"Excluding {e['n_overlap']} normalized index overlaps: n={e['queries']}, difference={e['mean_diff_pp']:.9f} pp; p={e['randomization_p']:.15f}; CI {e['bootstrap_ci95_pp']} pp.",'',
        '## Descriptive metrics','', '| Split | System | Queries | Acc@1 | Acc@3 | Acc@5 | MRR@10 |','|---|---|---:|---:|---:|---:|---:|']
    for sp,systems in r.get('descriptive_metrics',{}).items():
        for name,m in systems.items():lines.append(f"| {sp} | {name} | {m['queries']} | {m['top1_acc']:.6f} | {m['acc3']:.6f} | {m['acc5']:.6f} | {m['mrr10']:.6f} |")
    lines += ['', 'Environment, GPU timing, and sanity-check success must be read from separately persisted execution evidence; absent evidence means unknown.',
              'Inference conditions on fitted models. Concentration does not establish causation; lexical similarity does not establish false negatives. No configuration selection is implied.','']
    I.atomic_write(output,lambda p:p.write_text('\n'.join(lines),encoding='utf-8'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();write_report(a.results,a.output)
