#!/usr/bin/env python3
"""Serial GPU stages for this authorized overnight campaign; fail visibly."""
import json,os,subprocess,time
from pathlib import Path

ROOT=Path('/home/i_Angus/angus_LALM')
PY='/home/i_Angus/angus_MAI/.venv-research/bin/python'
V7=ROOT/'experiments/v007_20261209_trimodal_reasoning'
V8=ROOT/'experiments/v008_20261209_matched_audio_length'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
         TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4')

def run(script,args,log):
    print('START',script,*args,flush=True)
    with log.open('w') as f:subprocess.run([PY,'-u',str(script),*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('DONE',script,flush=True)

def main():
    deadline=time.monotonic()+14400
    while True:
        if (V7/'metadata.json').exists():
            try:meta=json.loads((V7/'metadata.json').read_text())
            except json.JSONDecodeError:meta={}
            if meta.get('status')=='complete':break
        if time.monotonic()>deadline:raise TimeoutError('v007 did not complete within four hours; inspect records/log')
        time.sleep(15)
    run(V7/'analyze.py',[],V7/'analysis.log')
    while True:
        free=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
        if float(free.strip())>19.2*1024:break
        if time.monotonic()>deadline:raise TimeoutError('GPU2 did not free enough memory; no other processes stopped')
        time.sleep(15)
    run(V8/'run.py',['extract'],V8/'extraction.log')
    run(V8/'analyze.py',[],V8/'analysis.log')
    run(V8/'compare.py',[],V8/'comparison.log')
    (ROOT/'experiments/overnight_controller_status.json').write_text(json.dumps(dict(status='complete',stages=['v007_analysis','v008_extract','v008_analysis','v008_compare']),indent=2)+'\n')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        (ROOT/'experiments/overnight_controller_status.json').write_text(json.dumps(dict(status='failed',error=repr(exc)),indent=2)+'\n')
        raise
