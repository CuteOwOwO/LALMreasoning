#!/usr/bin/env python3
"""Wait for immutable artifacts, then CPU analysis/report. No GPU allocations."""
import json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PYTHON='/home/i_Angus/angus_MAI/.venv-research/bin/python'
start=time.monotonic()
while not (ROOT/'features_index.jsonl').exists():
    if time.monotonic()-start>3600:raise TimeoutError('No features after one hour')
    time.sleep(10)
with (ROOT/'analyze.log').open('w') as log:subprocess.run([PYTHON,'-u',str(ROOT/'analyze.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
while json.loads((ROOT/'metadata.json').read_text())['status']!='complete':
    if time.monotonic()-start>5400:raise TimeoutError('Incomplete behavior after 90 minutes')
    time.sleep(10)
with (ROOT/'report.log').open('w') as log:subprocess.run([PYTHON,'-u',str(ROOT/'report.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
(ROOT/'postprocess_status.json').write_text(json.dumps(dict(status='complete',elapsed_seconds=time.monotonic()-start),indent=2)+'\n')
