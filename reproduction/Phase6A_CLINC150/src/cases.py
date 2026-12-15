"""Prespecified deterministic full-text success, failure and both-wrong evidence."""
import json
import pandas as pd
import adapter as P

def main():
    q=pd.read_csv(P.OUT/'tables/query_seed_changes.csv');test=P.C.load_csv(P.OUT/'data/test.csv');train,_,_=P.data();cases=[];cache={};r=P.registry()
    for contrast,g in q.groupby('contrast'):
        for category,key in [('left_win','left_only_seed_count'),('left_loss','right_only_seed_count'),('both_wrong','both_wrong_seed_count')]:
            chosen=g.sort_values([key,'query_id'],ascending=[False,True]).iloc[0];qid=int(chosen.query_id);maximum=int(chosen[key]);record={k:(int(v) if k.endswith('count') or k=='query_id' else v) for k,v in chosen.to_dict().items()};record.update(category=category,text=test[qid]['text'],selection_rule='max relevant5-seed count,then minimumqueryID',selected_count=maximum,category_present=maximum>0,seed13_top10={})
            for m in [chosen.left,chosen.right]:
                entry=next(e for e in r['runs'] if e['condition']==m and e['seed']==13)
                if m not in cache:cache[m]=[json.loads(l) for l in (P.OUT/'evaluation/test'/entry['run_id']/'predictions_top10.jsonl').read_text(encoding='utf-8').splitlines()]
                evidence=cache[m][qid];assert evidence['query_id']==qid
                record['seed13_top10'][m]=[{**h,'text':train[h['row']]['text']} for h in evidence['top10']]
            cases.append(record)
    P.save(P.OUT/'representative_cases.json',{'cases':cases,'warning':'Deterministic descriptive machine evidence, no human ambiguity adjudication; seed13 display alwaysfixed and may differ from aggregate seed direction. A zero selected_count means category absent, not a fabricated success/failure.'})

if __name__=='__main__':main()
