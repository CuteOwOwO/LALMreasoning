import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE
manifest = HERE/'jobs.json'
digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
jobs = json.loads(manifest.read_text())['jobs']
results = {}
for path in sorted(out.glob('block_*.json')):
    block = json.loads(path.read_text())
    assert block['manifest'] == digest
    for row in block['rows']:
        assert row['id'] not in results
        results[row['id']] = row
assert set(results) == set(range(len(jobs)))
recognition = defaultdict(list)
observations = []
for i,j in enumerate(jobs):
    row = results[i]
    gold = j['gold']
    margin = row['logits'][gold] - row['logits'][1-gold]
    assert math.isfinite(margin)
    acc = float(margin>0) + .5*(margin==0)
    top = row['top'].strip()==j['labels'][gold]
    observations.append((j,acc,top,margin))
    if j['task']=='recognize':
        recognition[j['source'],j['question_route']].append(margin>0)
assert all(len(v)==12 for v in recognition.values())
passed = {k for k,v in recognition.items() if all(v)}
cells = defaultdict(list)
for j,acc,top,margin in observations:
    labels = [j['task'],j['intro'],j['question_route'],j['target']]
    for subset in ['all',f"pair{j['pair']}"] + (['recognized'] if (j['source'],j['question_route']) in passed else []):
        cells['/'.join([subset,*labels])].append((acc,top,margin))
scores = {}
for key,items in sorted(cells.items()):
    acc,top,margin=zip(*items)
    scores[key] = dict(n=len(items),accuracy=mean(acc),top1=mean(top),margin=mean(margin))
contrasts = {}
for subset in sorted({k.split('/')[0] for k in cells}):
    for intro in ['original','neutral']:
        for route in ['text','slt']:
            for metric in ['accuracy','top1','margin']:
                def value(task, target):
                    return scores['/'.join([subset,task,intro,route,target])][metric]
                if '/'.join([subset,'direct',intro,route,'text']) in scores:
                    contrasts['/'.join([subset,intro,route,metric])] = (value('other','text')-value('other','sound')) - (value('direct','text')-value('direct','sound'))
summary = dict(n_predictions=len(results),reused=sum(r.get('reused',False) for r in results.values()),
               recognition_pass={q:sorted(s for s,r in passed if r==q) for q in ('text','slt')},
               cells=scores,contrasts=contrasts)
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for k,cell in scores.items():
    if k.startswith('all/'):
        print(k,cell['n'],round(cell['accuracy']*100,2),round(cell['top1']*100,2))
print('recognition pass', {k:len(v) for k,v in summary['recognition_pass'].items()})
