"""Post-hoc consistency on the same assignment, target and option order."""
from collections import Counter,defaultdict
from build import ROOT,build,json,save
groups=defaultdict(dict)
for b in build():
    rows=json.loads((ROOT/'omni'/f"{b['id']:03}.json").read_bytes())['rows']
    for j,r in zip(b['rows'],rows,strict=True):
        if j['visible'] and j['facts'] in ([0,1],[1,0]):
            key=(b['id'],j['target'],j['flip'])
            tag=(j['facts'][0],j['arm'],j['query'])
            assert tag not in groups[key]
            groups[key][tag]=int(j['gold']==r['decoded'][0])
assert len(groups)==48 and all(len(g)==12 for g in groups.values())
report={}
for left,right in [('novel/novel','novel/name'),('novel/novel','novel/sound'),
                   ('name/sound','novel/sound'),('name/name','novel/name'),
                   ('name/novel','novel/novel')]:
    u,v=left.split('/'),right.split('/')
    count=Counter()
    for g in groups.values():
        a,b=g[(1,*u)],g[(1,*v)]
        count['conflict_'+str(a)+str(b)]+=1
        if g[(0,*u)] and g[(0,*v)]:
            count['agree_both_then_conflict_'+str(a)+str(b)]+=1
    report[left+' -> '+right]=count
print(report)
if (ROOT/'paired.json').exists():
    assert json.loads((ROOT/'paired.json').read_bytes())==report
else:
    save('paired.json',report)
