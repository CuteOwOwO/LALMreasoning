import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent;V81=next(HERE.parent.glob('v081_*'))
sys.path.insert(0,str(V81));from common import write

def main():
    while True:
        p=V81/'controller_status.json'
        old=json.loads(p.read_text()) if p.exists() else {}
        if old.get('state')=='complete':break
        if old.get('state') in ('failed','analysis_failed'):raise RuntimeError(old)
        write(HERE/'controller_status.json',dict(state='waiting_for_v081',updated=time.time()))
        time.sleep(10)
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    procs={};logs=[]
    for s,gpu in [(0,'3'),(1,'2'),(2,'0')]:
        if (HERE/f'shard{s}'/'complete.json').exists():continue
        ee=env.copy();ee['CUDA_VISIBLE_DEVICES']=gpu
        log=(HERE/f'run{s}.log').open('a');logs.append(log)
        procs[s]=subprocess.Popen([sys.executable,'-u',str(HERE/'measure.py'),'--shard',str(s)],cwd=HERE,env=ee,stdout=log,stderr=subprocess.STDOUT)
    while any(p.poll() is None for p in procs.values()):
        write(HERE/'controller_status.json',dict(state='running',updated=time.time(),workers={s:dict(pid=p.pid,returncode=p.poll()) for s,p in procs.items()}))
        time.sleep(10)
    if any(p.returncode for p in procs.values()):
        write(HERE/'controller_status.json',dict(state='failed',codes={s:p.returncode for s,p in procs.items()}));return 1
    with (HERE/'analysis.log').open('a') as f:r=subprocess.run([sys.executable,'-u',str(HERE/'analyze.py')],cwd=HERE,env=env,stdout=f,stderr=subprocess.STDOUT)
    write(HERE/'controller_status.json',dict(state='complete' if r.returncode==0 else 'analysis_failed',returncode=r.returncode,ended=time.time()))
    return r.returncode

if __name__=='__main__':sys.exit(main())
