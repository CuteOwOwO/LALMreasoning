import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v081_*'))))
from common import sha

source = next(HERE.parent.glob('v121_*/manifest.json'))
data = json.loads(source.read_text())
for block in data['blocks']:
    jobs = []
    for j in block['jobs']:
        if j['task'] != 'shift' or j['mode'] == 'silence' or j['shift'] != 0:
            continue
        prefix, _ = j['prefix'].split('Question:')
        for reverse in (0,1):
            first, second = ('B','A') if reverse else ('A','B')
            question = f'Which event row matches the target? Reply with just {first} for the first event row or {second} for the second event row.'
            gold = j['event'] ^ j['row_order'] ^ reverse
            jobs.append(dict(j, task='recognize_in_table', prefix=prefix+'Question: '+question+'\n',
                             gold=gold, labels=['A','B'], reverse=reverse))
    assert len(jobs)==48
    block['jobs'] = jobs
data['seed']=1251212
data['parent']=sha(source)
with (HERE/'manifest.json').open('x') as out:
    json.dump(data,out,separators=(',',':'))
