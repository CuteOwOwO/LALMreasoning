#!/usr/bin/env python3
"""Continue the explicitly authorized campaign with serial GPU work."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path('/home/i_Angus/angus_LALM')
PY='/home/i_Angus/angus_MAI/.venv-research/bin/python'
V9=ROOT/'experiments/v009_20261209_modality_shift_intervention'
V10=ROOT/'experiments/v010_20261209_answer_position_padding_controls'
V11=ROOT/'experiments/v011_20261209_relation_text_preflight'
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
         TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4')

def wait_free():
    deadline=time.monotonic()+14400
    while True:
        free=float(subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free>19.2*1024:return
        if time.monotonic()>deadline:raise TimeoutError('GPU2 unavailable; no other processes stopped')
        time.sleep(15)

def run(folder,filename,log,gpu=False):
    if gpu:wait_free()
    print('START',folder.name,filename,flush=True)
    with (folder/log).open('w') as f:subprocess.run([PY,'-u',str(folder/filename)],cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('DONE',folder.name,filename,flush=True)

def main():
    deadline=time.monotonic()+14400
    while True:
        try:meta=json.loads((V9/'metadata.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):meta={}
        if meta.get('status')=='complete':break
        if time.monotonic()>deadline:raise TimeoutError('v009 unfinished; inspect its records and log')
        time.sleep(15)
    run(V9,'analyze.py','analysis.log')
    run(V10,'run.py','run.log',gpu=True)
    run(V10,'analyze.py','analysis.log')
    run(V11,'run.py','run.log',gpu=True)
    status=dict(status='complete',stages=['v009_analysis','v010_controls','v011_relation_text_preflight'])
    (ROOT/'experiments/followup_controller_status.json').write_text(json.dumps(status,indent=2)+'\n')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        (ROOT/'experiments/followup_controller_status.json').write_text(json.dumps(dict(status='failed',error=repr(exc)),indent=2)+'\n')
        raise
