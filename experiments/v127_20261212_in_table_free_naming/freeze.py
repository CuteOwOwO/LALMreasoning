import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v081_*'))))
from common import sha
source=next(HERE.parent.glob('v121_*/manifest.json'))
data=json.loads(source.read_text())
for b in data['blocks']:
    jobs=[]
    for j in b['jobs']:
        if j['task']!='shift' or j['mode']=='silence' or j['shift'] or j['col_order']:
            continue
        prefix, _=j['prefix'].split('Question:')
        # Preserve the final target line to match the audio placement and words.
        no_table=prefix.split('<|im_start|>user\n')[0]+'<|im_start|>user\n'+prefix.splitlines()[-1]+'\n'
        q='Question: What is the main event in the target? Reply with a short phrase only.\n'
        row=b['targets'][j['event']]
        old=dict(j,source=row['source'],category=row['category'])
        jobs.append(dict(old,context='table',prefix=prefix+q))
        if j['row_order']==0:
            jobs.append(dict(old,context='none',prefix=no_table+q))
    assert len(jobs)==18
    b['jobs']=jobs
data['seed']=1271212
data['parent']=sha(source)
with (HERE/'manifest.json').open('x') as out:
    json.dump(data,out,separators=(',',':'))
