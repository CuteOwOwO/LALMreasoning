from build import ROOT,V180,build,sha,json,PAIRS
from collections import defaultdict
from itertools import product
from statistics import mean
import re,math

def read(p):
    return json.loads(p.read_bytes())

def parse(p):
    lines=p.splitlines()
    target=p.split('Target animal: ')[1].splitlines()[0]
    opts=re.findall(r'[AB]: (\w+)\.',p)
    rows=[l for l in lines if l.startswith(('Game word for a baby ','The call of the ','The baby name for the ','The call name for the ','The code word for the '))]
    assert len(rows)==len(opts)==2 and len(set(opts))==2
    rule=[l for l in rows if target in l.split() or target+':' in l.split()]
    assert len(rule)==1
    return target,opts.index(rule[0].rstrip('.').split()[-1])

def pair_rows():
    ref={}
    for b in read(V180/'manifest.json'):
        if b['mode']!='text':continue
        d=read(V180/'omni'/f"{b['id']:03}.json")
        for x,y in zip(b['rows'],d['rows'],strict=True):
            if x['kind'] in 'AB' and x['switch'] is not None:
                ref[x['prompt']]=y
    rt=read(ROOT/'runtime.json')
    assert len(ref)==96 and sha(ROOT/'manifest.json')==rt['manifest']
    assert all(sha(ROOT.parent/n)==h for n,h in rt['scripts'].items())
    blocks=build()
    assert read(ROOT/'manifest.json')==blocks
    files={}
    checks=[]
    data=[]
    for b in blocks:
        path=ROOT/'omni'/f"{b['id']:03}.json"
        d=read(path)
        assert d['manifest']==rt['manifest']
        files[path.name]=sha(path)
        pairs=defaultdict(dict)
        for j,r in zip(b['rows'],d['rows'],strict=True):
            t,s,o,f=[j[k] for k in ['target','switch','order','flip']]
            name,gold=parse(j['prompt'])
            assert name==PAIRS[b['pair']][0][t] and gold==(t^f^s)
            if j['prompt'] in ref:
                y=ref.pop(j['prompt'])
                checks.append(dict(exact=r==y,top=r['top']==y['top'],gap=max(abs(a-c) for a,c in zip(y['fp'],r['fp']))))
            scores={}
            for idx,key in enumerate(['bf','fp']):
                z=r[key]
                assert all(math.isfinite(x) for x in z) and len(z)==2
                pred=r['top'][idx]
                if pred in (32,33):
                    assert z[pred-32]==max(z)
                scores[key]=dict(hit=int(pred==32+gold),invalid=int(pred not in (32,33)),tie=int(z[0]==z[1]),margin=z[gold]-z[1-gold])
            pairs[name,o,f][s]=scores
        assert len(pairs)==8
        for (name,o,f),z in pairs.items():
            assert sorted(z)==[0,1]
            data.append(dict(pair=b['pair'],group='old' if b['pair']<3 else 'new',name=name,order=o,flip=f,
                           style=b['style'],kind=b['kind'],words=b['words'],usual=z[0],swap=z[1]))
    assert not ref and len(checks)==96 and len(data)==960
    report=dict(exact=sum(c['exact'] for c in checks),same_top=sum(c['top'] for c in checks),max_diff=max(c['gap'] for c in checks))
    print(report)
    assert report['same_top']==96
    return data,files,report

def hit(r,key):
    return r['usual'][key]['hit']*r['swap'][key]['hit']

def stats(rs,key):
    x=[r['usual'][key] for r in rs]
    y=[r['swap'][key] for r in rs]
    return dict(n=len(rs),usual=sum(v['hit'] for v in x),swap=sum(v['hit'] for v in y),both=sum(hit(r,key) for r in rs),
                mu=mean(v['margin'] for v in x),ms=mean(v['margin'] for v in y),
                invalid=sum(v['invalid'] for v in x+y),ties=sum(v['tie'] for v in x+y))

def contrast(left,right,key):
    def ordered(rs):
        return {(r['name'],r['order'],r['flip']):hit(r,key) for r in rs}
    x,y=ordered(left),ordered(right)
    assert x.keys()==y.keys() and len(x)==len(left)==len(right)
    return dict(gain=sum(x[k]<y[k] for k in x),loss=sum(x[k]>y[k] for k in x),delta=(sum(y.values())-sum(x.values()))/len(x))

def summary(data,key):
    out={}
    for group in ['old','new']:
        cells=defaultdict(list)
        for r in data:
            if r['group']==group:
                cells[r['style']+r['kind']+r['words']].append(r)
        table={k:stats(v,key) for k,v in cells.items()}
        assert len(table)==20 and all(v['n']==24 for v in table.values())
        animal={k:{name:stats([r for r in v if r['name']==name],key) for name in sorted(set(t['name'] for t in v))} for k,v in cells.items()}
        comparisons={}
        effects={}
        for k in ['AA','BB']:
            comparisons[k]={style:contrast(cells['000'+k],cells[style+k],key) for style in ['001','010','100','111']}
            effects[k]={}
            for i,l in enumerate(('intro','rule','query')):
                diffs=[contrast(cells[t],cells[t[:i]+'1'+t[i+1:]],key)['delta'] for t in cells if t.endswith(k) and t[i]=='0']
                assert len(diffs)==4
                effects[k][l]=mean(diffs)
        out[group]=dict(table=table,animal=animal,compared=comparisons,effects=effects)
        print(key,group,'usual/swap/both')
        print(' '.join(f"{k} {v['usual']}/{v['swap']}/{v['both']}" for k,v in table.items()))
        print(effects)
    return out

if __name__=='__main__':
    rows,files,check=pair_rows()
    result=dict(replay=check,hashes=files,fp=summary(rows,'fp'),bf=summary(rows,'bf'))
    for nm,content in [('summary',result),('paired',rows)]:
        p=ROOT/(nm+'.json')
        if p.exists(): assert read(p)==content
        else:
            with p.open('x') as f: json.dump(content,f,indent=2,allow_nan=False)
