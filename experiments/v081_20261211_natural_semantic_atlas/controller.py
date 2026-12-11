"""Run the three independent data shards, then analyze; preserve all records."""
import os
from pathlib import Path
import subprocess
import sys
import time
from common import *

def main():
    assert (HERE/'controls'/'complete.json').exists()
    assert (HERE/'shard0'/'pilot_complete.json').exists()
    procs={};logs=[];started=time.time()
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for shard,gpu in [(0,'3'),(1,'2'),(2,'0')]:
        if (HERE/f'shard{shard}'/'complete.json').exists():continue
        log=(HERE/f'run{shard}.log').open('a');logs.append(log)
        childenv=env.copy();childenv['CUDA_VISIBLE_DEVICES']=gpu
        cmd=[sys.executable,'-u',str(HERE/'measure.py'),'--shard',str(shard),'--shards','3']
        p=subprocess.Popen(cmd,cwd=HERE,env=childenv,stdout=log,stderr=subprocess.STDOUT)
        procs[shard]=p
        write(HERE/'controller_status.json',dict(state='running',started=started,pid=os.getpid(),
            workers={str(k):v.pid for k,v in procs.items()},commands={str(shard):cmd}))
    while any(p.poll() is None for p in procs.values()):
        write(HERE/'controller_status.json',dict(state='running',started=started,pid=os.getpid(),updated=time.time(),
            workers={str(k):dict(pid=v.pid,returncode=v.poll()) for k,v in procs.items()},
            progress={str(k):json.loads((HERE/f'shard{k}'/'progress.json').read_text())
                      for k in range(3) if (HERE/f'shard{k}'/'progress.json').exists()}))
        time.sleep(10)
    failed={k:p.returncode for k,p in procs.items() if p.returncode}
    if failed:
        write(HERE/'controller_status.json',dict(state='failed',failed=failed,ended=time.time()));return 1
    with (HERE/'analysis.log').open('a') as log:
        result=subprocess.run([sys.executable,'-u',str(HERE/'analyze.py')],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
    write(HERE/'controller_status.json',dict(state='complete' if result.returncode==0 else 'analysis_failed',
          returncode=result.returncode,started=started,ended=time.time(),elapsed=time.time()-started))
    return result.returncode

if __name__=='__main__':sys.exit(main())
