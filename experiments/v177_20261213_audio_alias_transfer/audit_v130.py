"""Retrospective paired comparison. Read frozen outputs only."""
import json, math
from pathlib import Path
from hashlib import sha256
from collections import defaultdict, Counter

HERE = Path(__file__).resolve().parent
OLD = next(HERE.parent.glob('v130_*'))
raw = (OLD/'manifest.json').read_bytes()
digest = sha256(raw).hexdigest()
assert digest == '5332195accc6287b670cdacc03a6ccc61b481e4dc25a9872e326b4e3053191f8'
seen, hashes = defaultdict(dict), {}
duplicates = Counter()
raw_count = Counter()
for block in json.loads(raw)['blocks']:
    path = OLD/f"audio_block_{block['id']:03}.json"
    hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    output = json.loads(path.read_text())
    assert output['manifest'] == digest
    by_case = defaultdict(dict)
    for job, row in zip(block['jobs'],output['rows'],strict=True):
        a = job['arm']
        if job['task'] != 'direct' or not a.endswith(('_matched','_concept')):
            continue
        key = tuple(job[x] for x in ('event','row_order','col_order','shift'))
        assert not job['waves'] and a not in by_case[key]
        gold = job['gold']
        score = [sum(math.exp(x) for x in row['logits'][i:i+2]) for i in (0,2)]
        name = row['top'].strip().casefold() == job['labels'][gold].casefold()
        event = score[gold//2] > score[1-gold//2]
        by_case[key][a] = (job['prefix'], gold, name, event)
    for arms in by_case.values():
        assert len(arms)==6
        for family in ('natural','borrowed','novel'):
            raw_count[family]+=1
            c,m = (arms[family+'_'+x] for x in ('concept','matched'))
            assert m[1]==c[1]
            pk=(c[0],m[0])
            val=(block['pair'],c[1],c[2:],m[2:])
            if pk in seen[family]:
                duplicates[family]+=int(seen[family][pk]!=val)
            else:
                seen[family][pk]=val

def counts(rows, idx):
    x = Counter((c[idx],m[idx]) for _,_,c,m in rows)
    return dict(n=len(rows), concept=x[1,0]+x[1,1], matched=x[0,1]+x[1,1],
                gain=x[0,1],loss=x[1,0],delta_pp=round(100*(x[0,1]-x[1,0])/len(rows),3))

out = dict(parent=digest,blocks=hashes,comparison={})
for family,samples in seen.items():
    rows=list(samples.values())
    out['comparison'][family]=dict(raw=raw_count[family],duplicate_disagreements=duplicates[family],
        name=counts(rows,0),event=counts(rows,1),
        by_pair={i:counts([r for r in rows if r[0]==i],0) for i in sorted({r[0] for r in rows})})
    print(family,raw_count[family],duplicates[family],counts(rows,0),counts(rows,1))
with (HERE/'audit_v130.json').open('x') as f:
    json.dump(out,f,indent=2)
    f.write('\n')
