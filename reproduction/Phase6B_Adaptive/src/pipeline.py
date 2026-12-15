"""Wait for15 commits, then sequential validation-only consolidation."""
import subprocess,sys,time
import adapter as P
def main():
    last=-1
    while True:
        s=P.read(P.OUT/'RUN_STATUS.json') if (P.OUT/'RUN_STATUS.json').exists() else {}
        if any(v['status']=='failed' for v in s.values()):raise RuntimeError('Training failure:inspectRUN_STATUS; no automatic retraining')
        n=sum(v['status']=='training_complete' for v in s.values())
        if n!=last:print('COMMITTED',n,'/15',flush=True);last=n
        if n==15:break
        time.sleep(5)
    for script in ['evaluation.py','analysis.py','reports.py','figures.py']:
        print('BEGIN',script,flush=True)
        with (P.OUT/'logs'/script.replace('.py','.log')).open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-B',str(P.CODE/script)],cwd=P.ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        print('COMPLETE',script,flush=True)
    P.save(P.OUT/'ANALYSIS_STATUS.json',{'status':'complete','test_evaluations':0,'utc':P.now()})
if __name__=='__main__':main()
