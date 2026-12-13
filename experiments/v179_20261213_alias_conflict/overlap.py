"""Post-hoc. Count genuinely distinct conflict and agreement prompts."""
from build import build, ROOT, json
from collections import defaultdict

groups=defaultdict(dict)
for b in build():
    results=json.loads((ROOT/'omni'/f"{b['id']:03}.json").read_text())['rows']
    for j,r in zip(b['rows'],results,strict=True):
        if j['facts'] not in ([0,1],[1,0]):
            continue
        group=(j['visible'],j['arm'],j['query'],j['facts'][0])
        uid=j['prompt'],tuple(c['sha'] for c in j['waves'])
        value=(r['decoded'][0],j['gold'])
        assert groups[group].setdefault(uid,value)==value
for key in sorted(groups):
    if key[-1]:
        continue
    agree=groups[key]
    conflict=groups[key[:-1]+(1,)]
    shared=set(agree)&set(conflict)
    assert all(agree[x]==conflict[x] for x in shared)
    print(key[:-1],len(agree),len(conflict),len(shared),sum(a==b for a,b in conflict.values()))
