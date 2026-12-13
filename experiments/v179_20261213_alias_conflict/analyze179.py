from collections import defaultdict, Counter
from build import ROOT, build, json, sha, sys
import re
from math import isfinite
from statistics import mean

def check(b,j):
    p=j['prompt']
    animal=b['clips'][j['target']]['category']
    baby=dict(dog='puppy',cat='kitten',cow='calf',sheep='lamb',pig='piglet',frog='tadpole')[animal]
    opts=re.findall(r'[AB]: (\w+)\.',p)
    assert opts.index(baby)=='AB'.index(j['usual'])
    tags={tag:name for name,tag in re.findall(r'In this game, (\w+) and (\w+) refer',p)}
    assert len(tags)==2*j['visible']
    t=p.split('Target animal: ')[1].splitlines()[0]
    if j['waves']:
        assert 'AUDIO' in t and b['clips'][j['target']]['sha']==j['waves'][0]['sha']
        t=animal
    elif j['visible'] or j['arm']=='name':
        assert tags.get(t,t)==animal
    else:
        assert t in ('dax','wug')
    d={tags.get(k,k):v for k,v in re.findall(r'Game word for a baby (\w+): (\w+)\.',p)}
    assert len(d)==2
    value=d[tags.get(t,t)]
    gold=None if value=='unspecified' else 'AB'[opts.index(value)]
    assert j['gold']==gold
    if gold:
        assert (gold==j['usual'])==(j['facts'][j['target']]==j['target'])


def run(full):
    blocks=build()
    assert blocks==json.loads((ROOT/'manifest.json').read_bytes())
    rt=json.loads((ROOT/'runtime.json').read_bytes()) if full else {}
    for p,h in rt.get('scripts',{}).items():
        assert sha(ROOT.parent/p)==h
    unique={}
    groups=defaultdict(lambda:defaultdict(list))
    hashes={}
    for b in blocks:
        if full:
            path=ROOT/'omni'/f"{b['id']:03}.json"
            hashes[path.name]=sha(path)
            output=json.loads(path.read_bytes())
            assert output['manifest']==rt['manifest']==sha(ROOT/'manifest.json')
            assert len(output['rows'])==len(b['rows'])
        for idx,j in enumerate(b['rows']):
            check(b,j)
            uid=j['prompt'],tuple(c['sha'] for c in j['waves'])
            row=output['rows'][idx] if full else None
            assert unique.setdefault(uid,row)==row
            if not full:
                continue
            assert bool(row['audio'])==bool(j['waves'])
            for i,prec in enumerate(('bf','fp')):
                s=row[prec]
                assert all(map(isfinite,s))
                pred=row['decoded'][i]
                if pred in ('A','B'):
                    assert max(s)==s['AB'.index(pred)]
                L=(s[0]-s[1])*(1 if j['usual']=='A' else -1)
                kind='/'.join(('shown' if j['visible'] else 'hidden',j['arm'],j['query'],prec))
                for extra in ('',f"/{b['id']//4}"):
                    v=groups[kind+extra]
                    v['invalid'].append(int(pred not in ('A','B')))
                    if j['facts'] is None:
                        v['usual'].append(int(pred==j['usual']))
                        v['b'].append(L)
                    else:
                        t=j['target']
                        v['alpha'].append(L*(1 if j['facts'][t]==t else -1))
                        v['beta'].append(L*(1 if j['facts'][1-t]==t else -1))
                        if j['facts'][0]!=j['facts'][1]:
                            v['agree' if j['gold']==j['usual'] else 'conflict'].append(int(pred==j['gold']))
    print('checked 1920, unique',len(unique))
    if not full:
        return
    stats={}
    for key,v in sorted(groups.items()):
        assert len(v['agree'])==len(v['conflict'])==len(v['usual'])==(48 if key.count('/')==3 else 16)
        d={k:mean(a) for k,a in v.items()}
        d['selectivity']=d['alpha']-d['beta']
        d['n_each']=len(v['agree'])
        stats[key]=d
        if key.count('/')==3:
            print(key,' '.join(f'{k}={x:.3f}' for k,x in d.items()))
    x=stats['hidden/name/name/bf']
    y=stats['hidden/novel/novel/bf']
    checks=dict(controls=min(x['usual'],x['agree'],y['agree'])>=.8,
                saturated=min(x['conflict'],y['conflict'])>=.95,
                reverse=x['conflict']-y['conflict']>=.10)
    checks['candidate']=checks['controls'] and not checks['saturated'] and y['conflict']-x['conflict']>=.10 and y['agree']-x['agree']>=-.05 and y['selectivity']>=x['selectivity']
    print(checks)
    raw=json.dumps(dict(hashes=hashes,unique=len(unique),stats=stats,checks=checks),indent=2)+'\n'
    p=ROOT/'report.json'
    if p.exists():
        assert p.read_text()==raw
    else:
        with p.open('x') as f:
            f.write(raw)

if __name__=='__main__':
    assert sys.argv[1] in ('check','full')
    run(sys.argv[1]=='full')
