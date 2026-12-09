#!/usr/bin/env python3
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PY='/home/i_Angus/angus_MAI/.venv-research/bin/python'
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
         OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')

def main():
    deadline=time.monotonic()+14400
    while True:
        try:s=json.loads((PROJECT/'experiments/followup_controller_status.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):s={}
        if s.get('status')=='failed':raise RuntimeError('Previous controller failed: '+str(s))
        if s.get('status')=='complete':break
        if time.monotonic()>deadline:raise TimeoutError('Previous stages did not finish')
        time.sleep(15)
    for folder,script,log in [(PROJECT/'experiments/v011_20261209_relation_text_preflight','report.py','report.log'),
                              (ROOT,'run.py','run.log'),(ROOT,'analyze.py','analysis.log')]:
        if script=='run.py':
            while float(subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<=19.2*1024:
                if time.monotonic()>deadline:raise TimeoutError('GPU2 busy; did not stop others')
                time.sleep(15)
        print('START',folder.name,script,flush=True)
        with (folder/log).open('w') as f:subprocess.run([PY,'-u',str(folder/script)],cwd=PROJECT,env=ENV,stdout=f,stderr=subprocess.STDOUT,check=True)
        print('DONE',folder.name,script,flush=True)
    (ROOT/'pipeline_status.json').write_text('{"status":"complete"}\n')

if __name__=='__main__':
    try:main()
    except Exception as e:
        (ROOT/'pipeline_status.json').write_text(json.dumps(dict(status='failed',error=repr(e)))+'\n');raise
