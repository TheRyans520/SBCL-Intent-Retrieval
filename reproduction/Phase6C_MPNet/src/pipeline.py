"""Wait for25 registered training commits, then sequential frozen validation/test."""
import subprocess,sys,time
import adapter as P
def main():
    last=-1
    while True:
        state=P.read(P.OUT/'RUN_STATUS.json') if (P.OUT/'RUN_STATUS.json').exists() else {}
        if any(v['status']=='failed' for v in state.values()):raise RuntimeError('Trainingfailed;inspect,donotretrainunfavorableresults')
        n=sum(v['status']=='training_complete' for v in state.values())
        if n!=last:print('TRAINCOMMITTED',n,'/25',flush=True);last=n
        if n==25:break
        time.sleep(10)
    for script,args,name in [('evaluation.py',['val'],'validation'),('evaluation.py',['test'],'test_evaluation'),('analysis.py',[],'analysis'),('reports.py',[],'reports'),('figures.py',[],'figures')]:
        print('BEGIN',script,*args,flush=True)
        with (P.OUT/'logs'/(name+'.log')).open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-B',str(P.CODE/script),*args],cwd=P.ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        print('COMPLETE',script,*args,flush=True)
    P.save(P.OUT/'ANALYSIS_STATUS.json',{'status':'complete','new_fullfits':25,'newvalidationandtestsystems_each':26,'utc':P.now()})
if __name__=='__main__':main()
