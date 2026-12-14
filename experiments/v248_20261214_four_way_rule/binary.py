import json
from pathlib import Path
root = Path(__file__).resolve().parent
files = sorted(root.parent.glob('v240_*/*-original/audio.jsonl')) + [next(root.parent.glob('v247_*/lexical/audio.jsonl'))]
assert len(files) == 5
out = {}
for path in files:
    table = {}
    for row in map(json.loads, path.read_text().splitlines()):
        if row['prompt_order'] == 'm_first':
            key = (row['source'],row['candidate_order'],row['order'])
            table.setdefault(key,{})[row['mapping']] = row
    changes = []
    for pairs in table.values():
        a,b = pairs[0],pairs[1]
        assert a['correct'] != b['correct']
        changes.append(sum((1 if l==b['correct'] else -1)*(y-x) for l,x,y in zip('AB',a['logits'],b['logits'])))
    out[path.parent.name] = dict(n=len(table), correct=[sum(t[m]['top']==t[m]['correct'] for t in table.values()) for m in (0,1)], toward=sum(c>0 for c in changes), ties=changes.count(0), file=str(path.relative_to(root.parent)))
print(json.dumps(out,indent=2))
