from build import ROOT, build, sha, json, save, SEED, parent, root_parent
from collections import defaultdict
from itertools import combinations
import numpy as np
import re
import sys

def read(path):return json.loads(path.read_bytes())

def gold(block,row,c):
    p=row['prompt']
    targ=parent.EVENTS[block['pair']][block['target']][1]
    tags={*root_parent.BANKS[c['bank']][0]}
    words={*root_parent.BANKS[c['bank']][1]}
    if c.get('fmt',0)==0:
        event=dict(re.findall(r'If the event is (.*?), you receive the (\w+)(?: tag)?\.',p))
        exchange=dict(re.findall(r'If you trade the (\w+) tag, you receive the (\w+)\.',p))
    else:
        event={event:thing for thing,event in re.findall(r'The (\w+)(?: tag)? goes with (.*?)\.',p)}
        exchange=dict(re.findall(r'The (\w+) tag can be exchanged for the (\w+)\.',p))
    target=event[targ]
    assert (set(event.values())==tags) if exchange else (set(event.values())==words)
    answer=exchange[target] if exchange else target
    opts=re.findall(r'[AB]: (\w+)\.',p)
    assert set(opts)==words and opts[c['gold']]==answer

def data(full):
    blocks=build()
    assert blocks==read(ROOT/'manifest.json')
    if full:
        for part in (0,1):
            r=read(ROOT/f'runtime{part}.json')
            assert r['manifest']==sha(ROOT/'manifest.json')
            assert all(sha(ROOT.parent/k)==h for k,h in r['scripts'].items())
    out=[]
    for b in blocks:
        if full:
            p=ROOT/f"omni{b['id']%2}"/f"{b['id']:03}.json"
            d=read(p)
            assert d['id']==b['id'] and len(d['rows'])==len(b['rows'])
        result=defaultdict(list)
        for i,row in enumerate(b['rows']):
            for c in row['cells']:
                gold(b,row,c)
                if not full:continue
                pred=d['rows'][i]
                g=c['gold']
                v=(pred['top'][1]==32+g,pred['fp'][g]-pred['fp'][g^1])
                if c['track']=='cross': key=(c['track'],c['bank'],c['q'])
                else:key=(c['track'],c['bank'],c['fmt'],c['op'])
                result[key].append(v)
        if full:
            assert all(len(x)==32 for x in result.values())
            fields={k:b[k] for k in ('pair','category','cohort','mode','clips')}
            fields['scores']={'_'.join(map(str,k)):np.mean(v,axis=0).tolist() for k,v in result.items()}
            fields['hash']=sha(p)
            out.append(fields)
    print('verified',sum(len(b['rows']) for b in blocks),'unique prompts')
    return out

def summarize(data):
    report={}
    for cohort in ['text','bridge','new','sound']:
        subset=[r for r in data if r['cohort']==cohort or (cohort=='sound' and r['mode']=='sound')]
        by=defaultdict(list)
        for r in subset:
            for key,value in r['scores'].items():by[key].append(value)
        agg={k:np.mean(v,axis=0).tolist() for k,v in by.items()}
        by_pair={i:{k:np.mean([r['scores'][k] for r in subset if r['pair']==i],axis=0).tolist() for k in agg} for i in range(6)}
        m=np.array([[[[r['scores'][f'shared_{bank}_{fmt}_{op}'][1] for op in range(2)] for fmt in range(2)] for bank in range(2)] for r in subset])
        key=np.array([r['category'] for r in subset])
        f=m.mean(2)
        for j in sorted(set(key)):
            f[key==j]-=f[key==j].mean(0)
        effects=f[:,:,1]-f[:,:,0]
        r=float(np.corrcoef(effects.T)[0,1]) if np.min(effects.std(0))>1e-10 else None
        n=0
        hits=[]
        same_correct=[]
        for i,j in combinations(range(len(f)),2):
            if key[i]!=key[j]:continue
            n+=1
            both=np.array([[r['scores'][f'shared_{b}_{w}_0'][0] for b in range(2) for w in range(2)] for r in (subset[i],subset[j])])
            gap=f[i]-f[j]
            if ((gap[:,0]>.249999).all() and (gap[:,1]<-.249999).all()) or ((gap[:,0]<-.249999).all() and (gap[:,1]>.249999).all()):
                item=dict(i=i,j=j,category=key[i],gap=gap.tolist(),direct_rates=both.tolist())
                hits.append(item)
                if both.min()>=.9:same_correct.append(item)
        d=dict(n=len(subset),rates=agg,by_pair=by_pair,interaction_r=r,comparisons=n,crossings=hits,matched=same_correct)
        if cohort!='text':
            rng=np.random.default_rng(SEED)
            groups=[np.flatnonzero(key==j) for j in np.unique(key)]
            samples=np.concatenate([rng.choice(ix,size=(5000,len(ix)),replace=True) for ix in groups],axis=1)
            a=effects[samples].copy()
            for k in np.unique(key):
                pick=key[samples[0]]==k
                a[:,pick]-=a[:,pick].mean(1,keepdims=True)
            den=np.sqrt((a[:,:,0]**2).sum(-1)*(a[:,:,1]**2).sum(-1))
            rr=(a[:,:,0]*a[:,:,1]).sum(-1)/np.maximum(den,1e-12)
            d['r_interval']=np.quantile(rr,[.025,.975]).tolist()
        print(cohort,{k:round(x[0],4) for k,x in agg.items()},'r',r,'cross',len(hits),len(same_correct))
        report[cohort]=d
    return report

if __name__=='__main__':
    rows=data(sys.argv[1]=='full')
    if rows:
        save('recordings.json',rows)
        save('summary.json',summarize(rows))
