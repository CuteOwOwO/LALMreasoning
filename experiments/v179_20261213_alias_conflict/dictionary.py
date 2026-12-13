"""Post-hoc: hold everything except the two dictionary sentences byte-identical."""
from collections import Counter,defaultdict
import re
from build import build,ROOT,json
groups=defaultdict(dict)
for b in build():
    rows=json.loads((ROOT/'omni'/f"{b['id']:03}.json").read_bytes())['rows']
    for j,r in zip(b['rows'],rows,strict=True):
        if not j['visible'] or j['arm']!=j['query'] or j['facts'] not in ([0,1],[1,0]):
            continue
        prompt,n=re.subn(r'In this game, \w+ and \w+ refer to the same animal\.\n','',j['prompt'])
        assert n==2
        key=(j['arm'],prompt,j['gold'])
        tag=j['facts'][0]
        if j['arm']=='name':
            tag=int(re.search(r'In this game, \w+ and (\w+)',j['prompt'])[1]=='wug')
        assert tag not in groups[key]
        groups[key][tag]=int(r['decoded'][0]==j['gold'])
counts=defaultdict(Counter)
for (arm,prompt,gold),d in groups.items():
    assert len(d)==2
    counts[arm][str(d[0])+str(d[1])]+=1
assert sum(counts['novel'].values())==sum(counts['name'].values())==48
print(dict(counts))
