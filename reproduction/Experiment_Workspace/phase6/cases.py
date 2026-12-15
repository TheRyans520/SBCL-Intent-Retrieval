"""Predeclared case selection, preserving favorable/unfavorable/both-wrong cases."""
import json
from pathlib import Path
import shared6 as P
def main():
    P.ready();q=P.pd.read_csv(P.OUT/'tables/query_seed_changes.csv');test=P.test_data();train,index,valid=P.train_data();selected=[]
    for comp in ['vanilla','original_random']:
        g=q[q.comparator==comp];chosen=[]
        for category,col in [('sbcl_win','sbcl_only_seed_count'),('sbcl_loss','comparator_only_seed_count'),('both_wrong','both_wrong_seed_count')]:
            take=g[~g.query_id.isin(chosen)] if category=='both_wrong' else g
            take=take[take[col]>0].sort_values([col,'query_id'],ascending=[False,True])
            if take.empty:selected.append({'comparator':comp,'category':category,'status':'no eligible case'});continue
            row=take.iloc[0];qid=int(row.query_id);chosen.append(qid);evidence={}
            for method in ['sbcl',comp]:
                path=P.OUT/f'runs/P6_{method}_s13/predictions_test.jsonl'
                rec=next(r for r in map(json.loads,path.read_text(encoding='utf-8').splitlines()) if r['query_id']==qid)
                rec['top10']=[{**h,'text':train[h['row']]['text']} for h in rec['top10']];evidence[method]=rec
            selected.append({'comparator':comp,'category':category,'query_id':qid,'text':test[qid]['text'],'gold':test[qid]['category'],
                'sbcl_win_seeds':int(row.sbcl_only_seed_count),'comparator_win_seeds':int(row.comparator_only_seed_count),'both_wrong_seeds':int(row.both_wrong_seed_count),
                'mean_margin_difference':float(row.mean_margin_difference),'seed13_evidence':evidence,
                'interpretation_status':'Machine-selected factual retrieval example; not human annotation, ambiguity or false-negative diagnosis. Selection aggregates5 seeds; displayed evidence is always seed13.'})
    P.save(P.OUT/'representative_cases.json',selected)
    lines=['# Deterministic test cases','', 'Main3073 queries only. Maximal exclusive-seed-count then smallest query ID, as frozen before outputs; both-wrong excludes earlier selected cases. Seed13 display may differ from aggregate direction. Both favorable and unfavorable cases retained; no human semantic claims.','']
    for c in selected:
        if 'query_id' not in c:lines.append(str(c));continue
        lines+= [f'## {c["comparator"]}: {c["category"]} — query {c["query_id"]}', '',c['text'],'',f'Gold: `{c["gold"]}`. Across5 seeds SBCL-only/comparator-only/both-wrong={c["sbcl_win_seeds"]}/{c["comparator_win_seeds"]}/{c["both_wrong_seeds"]}; mean margin change={c["mean_margin_difference"]:+.6f}.','']
        for m,r in c['seed13_evidence'].items():lines.append(f'- seed13 {m}: top1 `{r["top10"][0]["label"]}`, score {r["top10"][0]["score"]:.6f}, correct={r["top1_correct"]}.')
        lines.append('')
    (P.OUT/'QUERY_CASES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':main()
