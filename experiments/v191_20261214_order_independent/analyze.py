from build import ROOT,PARENT,SEED,build,sha,save,json
import numpy as np
from itertools import combinations
from collections import defaultdict
import importlib.util
import sys
import re

def read(p):return json.loads(p.read_bytes())
spec=importlib.util.spec_from_file_location('analyze189',PARENT/'analyze.py')
parent_analysis=importlib.util.module_from_spec(spec)
saved_build=sys.modules['build']
try:
    sys.modules['build']=saved_build.parent
    spec.loader.exec_module(parent_analysis)
finally:
    sys.modules['build']=saved_build

def gold(b,r):
    target=saved_build.parent.EVENTS[b['pair']][b['target']][1]
    opts=re.findall(r'[AB]: ([^\.]+)\.',r['prompt'])
    if r['op']<0:answer=target
    else:
        labels=dict(re.findall(r'If the event is (.*?), you receive the (\w+) tag\.',r['prompt']))
        trades=dict(re.findall(r'If you trade the (\w+) tag, you receive the (\w+)\.',r['prompt']))
        answer=labels[target]
        if r['op']:answer=trades[answer]
    assert opts[r['gold']]==answer

def data(full):
    out=[]
    blocks=build()
    assert blocks==read(ROOT/'manifest.json')
    if full:
        runs=[read(ROOT/f'runtime{i}.json') for i in (0,1)]
        for r in runs:
            assert r['manifest']==sha(ROOT/'manifest.json')
            assert all(sha(ROOT.parent/k)==h for k,h in r['scripts'].items())
    for b in blocks:
        for j in b['rows']:gold(b,j)
        if not full:continue
        p=ROOT/f"omni{b['id']%2}"/f"{b['id']:03}.json"
        d=read(p)
        assert d['manifest']==runs[0]['manifest'] and d['id']==b['id']
        hit=[]
        margin=[]
        for row, z in zip(b['rows'],d['rows'],strict=True):
            g=row['gold']
            hit.append(z['top'][1]==32+g)
            margin.append(z['fp'][g]-z['fp'][g^1])
        h=np.asarray(hit[2:]).reshape((2,)*7)
        m=np.asarray(margin[2:]).reshape((2,)*7)
        pairs_first=(h[:,1].all(axis=1)).mean((1,2,3,4))
        pairs_second=(h[:,1].all(axis=2)).mean((1,2,3,4))
        # (bank,op,switch,trade,first,second,flip). Both map settings correct holding everything else fixed.
        fixed=m[:,1].mean((3,4,5))
        out.append(dict(category=b['category'],mode=b['mode'],pair=b['pair'],cohort=b['cohort'],hash=sha(p),
                        clip=b['clips'][0] if b['clips'] else None,rec=hit[:2],
                        p=h.mean((2,3,4,5,6)).tolist(),m=m.mean((2,3,4,5,6)).tolist(),
                        first=pairs_first.tolist(),second=pairs_second.tolist(),map_margin=fixed.tolist()))
    print('Verified',sum(len(b['rows']) for b in blocks),'prompts')
    return out

def model_summary(data):
    result={}
    for mode in ['text','sound','new','bridge','matched']:
        group=[r for r in data if (r['mode']==mode or r['cohort']==mode or
               (mode=='matched' and r['mode']=='sound' and all(r['rec']) and min(np.asarray(r['p'])[:,0])>=.90))]
        h=np.array([r['p'] for r in group])
        label=np.array([r['category'] for r in group])
        d=dict(n=len(group),accuracy=h.mean(0).tolist(),rec=np.mean([r['rec'] for r in group]),
               first=np.mean([r['first'] for r in group],0).tolist(),second=np.mean([r['second'] for r in group],0).tolist())
        if mode=='text':
            d['by_pair']={p:h[[r['pair']==p for r in group]].mean(0).tolist() for p in range(6)}
            d['passed']=(h.mean(0)>=.8).all(0).tolist()
        else:
            x=np.array([r['m'] for r in group])
            d['base']=parent_analysis.reliability(x,label,False)
            d['interaction']=parent_analysis.reliability(x,label,True)
            d['crossings']=parent_analysis.crossings(x,[dict(r,animal=r['category']) for r in group])
            # Leave the same source out of the two category means.
            u=x[:,0];v=x[:,1]
            d['holdout_n']=len(x)
            d['op_r']=[parent_analysis.corr(parent_analysis.group_center(u,label)[:,i],
                                             parent_analysis.group_center(v,label)[:,i]) for i in range(2)]
        result[mode]=d
        print(mode,{k:v for k,v in d.items() if k not in ('crossings','by_pair')},flush=True)
        if 'crossings' in d:print('crossings',d['crossings']['crossings'],d['crossings']['n'])
    return result

if __name__=='__main__':
    rows=data(sys.argv[1]=='full')
    if rows:
        save('recordings.json',rows)
        save('summary.json',model_summary(rows))
