"""Sequential post-training workflow; never evaluates test before the frozen gate."""
import subprocess,sys,time
import adapter as P

def main():
    last=-1
    while True:
        states=P.read(P.OUT/'RUN_STATUS.json') if (P.OUT/'RUN_STATUS.json').exists() else {}
        failed={k:v for k,v in states.items() if v['status']=='failed'}
        if failed:raise RuntimeError(f'Training failed; post-training gate remains closed:{failed}')
        count=sum(v['status']=='training_complete' for v in states.values())
        if count!=last:print('REGISTERED TRAINING COMPLETE',count,'/25',flush=True);last=count
        if count==25:break
        time.sleep(5)
    for script,args,log in [('evaluation.py',['val'],'validation'),('evaluation.py',['test'],'test_evaluation'),('analysis.py',['training'],'training_analysis'),('analysis.py',['statistics'],'statistics'),('cases.py',[],'cases'),('reports.py',[],'reports'),('figures.py',[],'figures')]:
        print('BEGIN',script,*args,flush=True)
        with (P.OUT/'logs'/f'{log}.log').open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-B',str(P.CODE/script),*args],cwd=P.ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        print('COMPLETE',script,*args,flush=True)
    P.save(P.OUT/'ANALYSIS_STATUS.json',{'status':'complete','utc':P.now(),'next':'Independent release verification, manual figure inspection, project status and lightweight packaging'})

if __name__=='__main__':main()
