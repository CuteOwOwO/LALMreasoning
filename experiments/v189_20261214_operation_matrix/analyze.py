from build import ROOT, V81, SEED, EVENTS, BANKS, build, sha, json, save
from itertools import combinations
from collections import Counter
import numpy as np
import re
import sys

def read(path):
    return json.loads(path.read_bytes())

def check_prompt(block, row):
    labels = [name for _, name in EVENTS[block['pair']]]
    target = labels[block['target']]
    opts = re.findall(r'[AB]: ([^\.]+)\.',row['prompt'])
    assert len(opts)==2 and len(set(opts))==2
    if row['op']==-1:
        answer=target
    else:
        tags=dict(re.findall(r'If the event is (.*?), you receive the (\w+) tag\.',row['prompt']))
        trades=dict(re.findall(r'If you trade the (\w+) tag, you receive the (\w+)\.',row['prompt']))
        assert set(tags)==set(labels) and set(trades)==set(tags.values())
        if row['op']==1:
            target=labels[1-block['target']]
        answer=tags[target]
        if row['op']==2:
            answer=trades[answer]
    assert opts[row['gold']]==answer

def load_arrays(full):
    blocks=build()
    assert blocks==read(ROOT/'manifest.json')
    files={p.stem:p for p in V81.glob('shard*/*_sound.json')}
    if full:
        runtimes=[read(ROOT/f'runtime{i}.json') for i in range(2)]
        for r in runtimes:
            assert sha(ROOT/'manifest.json')==r['manifest']
            assert all(sha(ROOT.parent/k)==h for k,h in r['scripts'].items())
    data=[]
    for b in blocks:
        for r in b['rows']:
            check_prompt(b,r)
        if not full: continue
        p=ROOT/f"omni{b['id']%2}"/f"{b['id']:03}.json"
        raw=read(p)
        assert raw['id']==b['id'] and raw['manifest']==runtimes[0]['manifest']
        assert len(raw['rows'])==len(b['rows'])
        for target in range(2) if b['mode']=='mute' else [b['target']]:
            opposite=target!=b['target']
            margin=np.zeros((2,3,2,8))
            hit=np.zeros_like(margin)
            raw_bf=np.zeros_like(margin)
            rec=[]
            for row, pred in zip(b['rows'],raw['rows'],strict=True):
                g=row['gold']^opposite
                z=pred['fp']
                assert np.isfinite(z).all()
                if pred['top'][1] in (32,33):
                    assert max(z)==z[pred['top'][1]-32]
                m=z[g]-z[1-g]
                h=pred['top'][1]==32+g
                if row['op']==-1:
                    rec.append((m,h))
                    continue
                k=4*row['switch']+2*row['trade']+row['flip']
                a=(row['bank'],row['op'],row['wording'],k)
                margin[a]=m
                hit[a]=h
                raw_bf[a]=pred['top'][0]==32+g
            result=dict(mode=b['mode'],animal=EVENTS[b['pair']][target][0],pair=b['pair'],target=target,
                        margin=margin.tolist(),hit=hit.tolist(),bf=raw_bf.tolist(),rec=rec,hash=sha(p))
            if b['mode']=='sound':
                clip=b['clips'][0]
                old_path=files[clip['id']+'_sound']
                old=read(old_path)
                assert old['category']==b['category'] and old['source']==clip['source']
                old_strength=[]
                for i in range(2):
                    z=np.asarray(old['answers'][f'r{i}']['logits'])
                    g=3*i
                    old_strength.append(float(z[g]-np.logaddexp.reduce(np.delete(z,g))))
                result.update(clip=clip,old=old_strength,old_hash=sha(old_path),
                              high=all(t[1] for t in rec) and min(old_strength)>=float(np.log(9)))
            data.append(result)
    print('Verified',sum(len(b['rows']) for b in blocks),'prompts',len(data),'evaluated blocks')
    return data

def group_center(x, labels):
    y=x.copy()
    for k in sorted(set(labels)):
        ix=np.flatnonzero(labels==k)
        y[ix]-=y[ix].mean(axis=0)
    return y

def interaction(x,labels):
    return group_center(x-x.mean(-1,keepdims=True),labels)

def corr(a,b):
    a,b=a.ravel(),b.ravel()
    a=a-a.mean()
    b=b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-9 else None

def reliability(x,labels,remove_mean):
    rng=np.random.default_rng(SEED)
    f=interaction if remove_mean else group_center
    y=f(x,labels)
    r=corr(y[:,0],y[:,1])
    if r is None:return dict(r=None)
    groups=[np.flatnonzero(labels==k) for k in sorted(set(labels))]
    samples=np.concatenate([rng.choice(ix,size=(3000,len(ix)),replace=True) for ix in groups],axis=1)
    a=y[samples,0];b=y[samples,1]
    c=labels[samples[0]]
    for k in set(c):
        where=np.flatnonzero(c==k)
        a[:,where]-=a[:,where].mean(1,keepdims=True)
        b[:,where]-=b[:,where].mean(1,keepdims=True)
    a=a.reshape(len(a),-1);b=b.reshape(len(b),-1)
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    d=(a*b).sum(-1)[den>1e-10]/den[den>1e-10]
    return dict(r=r,ci=np.quantile(d,[.025,.975]).tolist(),
                by_operation=[corr(y[:,0,k],y[:,1,k]) for k in range(y.shape[-1])])

def crossings(x,group):
    samples=[]
    pair_counts=Counter()
    total=0
    for i,j in combinations(range(len(x)),2):
        if group[i]['animal']!=group[j]['animal']:continue
        total+=1
        gap=x[i]-x[j]
        win=(gap>=.25).all(axis=0)
        loss=(gap<=-.25).all(axis=0)
        if win.any() and loss.any():
            pair_counts[group[i]['animal']]+=1
            samples.append(dict(i=group[i]['clip']['id'],j=group[j]['clip']['id'],gap=gap.tolist()))
    return dict(n=total,crossings=len(samples),by_category=pair_counts,samples=samples)

def result(data):
    out={}
    for mode in ['text','sound','mute','high']:
        group=[r for r in data if (r['mode']==mode or (mode=='high' and r.get('high',False)))]
        labels=np.array([r['animal'] for r in group])
        h=np.array([r['hit'] for r in group])
        margin=np.array([r['margin'] for r in group]).mean(-1)
        x=margin.mean(-1)
        d=dict(n=len(group),rec=float(np.array([r['rec'] for r in group])[...,1].mean()),accuracy=h.mean((0,4)).tolist(),
               bf=np.array([r['bf'] for r in group]).mean((0,4)).tolist(),margin=x.mean(0).tolist(),
               by_pair={int(p):h[[r['pair']==p for r in group]].mean((0,4)).tolist() for p in sorted({r['pair'] for r in group})})
        if mode in ['sound','high']:
            d.update(base=reliability(x,labels,False),interactions=reliability(x,labels,True),
                     within_book=[reliability(margin[:,i].swapaxes(1,2),labels,True) for i in range(2)],
                     crossings=crossings(x,group))
        out[mode]=d
        print(mode,{k:v for k,v in d.items() if k not in ['crossings','by_pair']},flush=True)
        if 'crossings' in d:print('crossings',d['crossings']['crossings'],'/',d['crossings']['n'])
    return out

if __name__=='__main__':
    data=load_arrays(sys.argv[1]=='full')
    if data:
        save('recordings.json',data)
        save('summary.json',result(data))
