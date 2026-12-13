from build import ROOT,V180,V183,SEED,build,sha,json,re,sys
from collections import defaultdict
from statistics import mean
import numpy as np
import math

def read(p):
    return json.loads(p.read_bytes())

def audit(full):
    blocks=build()
    assert read(ROOT/'manifest.json')==blocks
    if full:
        rt=read(ROOT/'runtime.json')
        assert sha(ROOT/'manifest.json')==rt['manifest']
        assert all(sha(ROOT.parent/p)==h for p,h in rt['scripts'].items())
    count=0
    hashes={}
    checked=defaultdict(int)
    pairs=defaultdict(dict)
    for b in blocks:
        audio=b['mode']=='sound'
        if full:
            path=ROOT/'omni'/f"{b['id']:03}.json"
            hashes[path.name]=sha(path)
            raw=read(path)
            assert raw['manifest']==rt['manifest'] and len(raw['rows'])==len(b['rows'])
            ref=read((V180 if audio else V183)/'omni'/f"{b['parent']:03}.json")['rows']
        for ix,j in enumerate(b['rows']):
            p=j['prompt']
            k=j['style'] if audio else b['style']
            animal=b['clips'][0]['category'] if audio else p.split('Target animal: ')[1].splitlines()[0]
            source=b['clips'][0]['source'] if audio else animal
            if audio:
                assert j['waves'][0]['sha']==b['clips'][0]['sha'] and p.count('<|AUDIO|>')==1
            group='sound' if audio else 'old' if b['pair']<3 else 'new'
            lines=[l for l in p.splitlines() if re.search(r'a baby '+animal+r'\b',l)]
            assert len(lines)==1
            opts=re.findall(r'[AB]: (\w+)\.',p)
            val=lines[0].split(', ')[1].split()[0] if k==5 else lines[0].rstrip('.').split()[-1]
            gold=opts.index(val)
            s=j['switch']
            assert gold==j['target']^j['flip']^s
            count+=1
            if not full: continue
            r=raw['rows'][ix]
            assert r['audio']==125*int(audio)
            if k==0:
                assert r==ref[j['ref']]
                checked[group]+=1
            key=(group,source,animal,k,j['order'],j['flip'])
            assert s not in pairs[key]
            pairs[key][s]={}
            for i,head in enumerate(['bf','fp']):
                pred=r['top'][i]
                z=r[head]
                assert all(math.isfinite(v) for v in z)
                if pred in [32,33]: assert z[pred-32]==max(z)
                pairs[key][s][head]=dict(ok=int(pred==32+gold),margin=z[gold]-z[1-gold],tie=int(z[0]==z[1]),other=int(pred not in [32,33]))
    print('checked',count,dict(checked))
    if full:
        assert checked==dict(old=48,new=48,sound=384)
        assert len(pairs)==864 and all(len(z)==2 for z in pairs.values())
        rows=[dict(group=g,source=i,animal=a,k=k,order=o,flip=f,usual=z[0],swap=z[1]) for (g,i,a,k,o,f),z in pairs.items()]
        return rows,dict(checked=checked,hashes=hashes,numpy=np.__version__)

def hits(r,head):
    return r['usual'][head]['ok']*r['swap'][head]['ok']

def stats(rows,head):
    u=[r['usual'][head] for r in rows]
    v=[r['swap'][head] for r in rows]
    return dict(n=len(rows),usual=sum(x['ok'] for x in u),swap=sum(x['ok'] for x in v),
                both=sum(hits(r,head) for r in rows),invalid=sum(x['other'] for x in u+v),ties=sum(x['tie'] for x in u+v),
                usual_margin=mean(x['margin'] for x in u),swap_margin=mean(x['margin'] for x in v))

def compare(base,new,head):
    def index(rows):
        return {(r['animal'],r['source'],r['order'],r['flip']):hits(r,head) for r in rows}
    x=index(base)
    y=index(new)
    assert len(x)==len(base)==len(new) and x.keys()==y.keys()
    diff=[y[i]-x[i] for i in x]
    out=dict(gain=diff.count(1),loss=diff.count(-1),delta=mean(diff))
    if base[0]['group']=='sound':
        table=defaultdict(lambda:defaultdict(list))
        for i in x:
            table[i[0]][i[1]].append(y[i]-x[i])
        rng=np.random.default_rng(SEED)
        res=[]
        for animal in sorted(table):
            d=table[animal]
            assert len(d)==8 and all(len(a)==4 for a in d.values())
            res.append(rng.choice([mean(d[i]) for i in sorted(d)],size=(5000,8),replace=True).mean(1))
        assert len(res)==6
        out['ci']=np.quantile(np.mean(res,axis=0),[.025,.975]).tolist()
    return out

def report(rows,head):
    out={}
    for g in ['old','new','sound']:
        cats=defaultdict(list)
        for r in rows:
            if r['group']==g:cats[r['k']].append(r)
        assert sorted(cats)==([0,3,4] if g=='sound' else list(range(6)))
        table={}
        for k,rs in cats.items():
            table[k]=dict(**stats(rs,head),**compare(cats[0],rs,head))
            table[k]['animal']={a:stats([r for r in rs if r['animal']==a],head) for a in sorted(set(r['animal'] for r in rs))}
            print(head,g,k,{l:round(v,4) if type(v)==float else v for l,v in table[k].items() if l!='animal'})
        out[g]=dict(table=table)
        if g!='sound':
            a,b,c,d=[table[k]['both']/24 for k in range(4)]
            out[g].update(the=(b-a+d-c)/2,is_effect=(c-a+d-b)/2,interaction=d-b-c+a)
    return out

if __name__=='__main__':
    if sys.argv[1]=='check':audit(False)
    else:
        rows,summary=audit(True)
        for head in ('fp','bf'):
            summary[head]=report(rows,head)
        for name,obj in [('summary',summary),('paired',rows)]:
            p=ROOT/(name+'.json')
            if p.exists():assert read(p)==json.loads(json.dumps(obj))
            else:
                with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)
