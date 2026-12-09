#!/usr/bin/env python3
import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
start=time.monotonic()
while True:
    p=ROOT/'metadata.json'
    if p.exists() and json.loads(p.read_text()).get('status')=='complete':break
    if time.monotonic()-start>3600:raise TimeoutError('v014 did not complete; inspect run log')
    time.sleep(10)
with (ROOT/'analysis.log').open('w') as f:subprocess.run(['/home/i_Angus/angus_MAI/.venv-research/bin/python',str(ROOT/'analyze.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
(ROOT/'postprocess_status.json').write_text(json.dumps(dict(status='complete',elapsed_seconds=time.monotonic()-start),indent=2)+'\n')
