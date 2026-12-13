from pathlib import Path
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
V81=next(ROOT.parent.glob('v081_*'))
V189=next(ROOT.parent.glob('v189_*'))
V191=next(ROOT.parent.glob('v191_*'))
SEED=1921214

def read(path):return json.loads(path.read_bytes())

def feat(data):
    spec=read(V81/'acoustic_style_features.json')
    pack=np.load(V81/'features_sound.npz')
    index={k:i for i,k in enumerate(pack['ids'])}
    a,b=[],[]
    for r in data:
        c=r['clip']
        key=c['id']+'_sound'
        a.append(spec[key][1:5]+r['old'])
        b.append(pack['entrance'][index[key]])
    b=np.asarray(b,dtype=float)
    b/=np.linalg.norm(b,axis=1,keepdims=True)
    return np.asarray(a),b

def center(train,test,cat,ct):
    z=train.copy()
    x=test.copy()
    for c in sorted(set(cat)):
        m=train[cat==c].mean(0)
        z[cat==c]-=m
        x[ct==c]-=m
    assert set(ct)<=set(cat)
    return z,x

def kernel(a,b):
    norm=float((a*a).sum(1).mean())
    assert norm>0
    return a@a.T/norm,b@a.T/norm

def fit(a,a1,h,h1,cat,ct,y,lam,extra):
    aa,bb=center(a,a1,cat,ct)
    sd=np.maximum(aa.std(0),1e-8)
    k,v=kernel(aa/sd,bb/sd)
    if extra:
        a,b=center(h,h1,cat,ct)
        add,cross=kernel(a,b)
        k=(k+add)/2
        v=(v+cross)/2
    z,_=center(y,y,cat,cat)
    return v@np.linalg.solve(k+lam*np.eye(len(k)),z)

def labels(x):
    return np.stack((x.mean(-1),x[...,1]-x[...,0]),axis=-1)

def rank_scores(p,y,cats):
    vals=[]
    for c in np.unique(cats):
        chosen=np.flatnonzero(cats==c)
        assert len(chosen)==4
        pair=np.array(list(combinations(chosen,2)))
        i,j=pair.T
        vals.append(((np.sign(p[i]-p[j])*np.sign(y[i]-y[j])+1)/2).mean(0))
    return np.asarray(vals)

def metric(p,y,cats):
    q,_=center(p,p,cats,cats)
    b,_=center(y,y,cats,cats)
    den=np.linalg.norm(q,axis=0)*np.linalg.norm(b,axis=0)
    r=(q*b).sum(0)/np.maximum(den,1e-12)
    scores=rank_scores(p,y,cats)
    return dict(r=[float(x) if d>0 else None for x,d in zip(r,den)],rank=scores.mean(0).tolist(),
        rmse=np.sqrt(((q-b)**2).mean(0)).tolist()),scores

def main():
    old=[r for r in read(V189/'recordings.json') if r['mode']=='sound']
    train=[r for r in old if r['clip']['fold']<5]
    result=read(V191/'recordings.json')
    new=[r for r in result if r['cohort']=='new']
    assert len(train)==118 and len(new)==48
    assert not ({r['clip']['source'] for r in old}&{r['clip']['source'] for r in new})
    files={p.stem:p for p in V81.glob('shard*/*_sound.json')}
    for r in new:
        c=r['clip']
        source=read(files[c['id']+'_sound'])
        assert source['source']==c['source'] and source['category']==r['category']
        r['old']=[]
        for i in range(2):
            z=np.array(source['answers'][f'r{i}']['logits'])
            r['old'].append(float(z[3*i]-np.logaddexp.reduce(np.delete(z,3*i))))
    low, hidden=feat(train)
    low1,hidden1=feat(new)
    cats=np.array([r['animal'] for r in train])
    ct=np.array([r['category'] for r in new])
    fold=np.array([r['clip']['fold'] for r in train])
    yc=labels(np.array([r['margin'] for r in train]).mean((1,3,4))[:,[0,2]])
    y=labels(np.array([r['m'] for r in new]))
    report={}
    predictions={}
    for name,extra in [('baseline',False),('with_entrance',True)]:
        lambdas=[.01,.1,1,10]
        errs=[]
        for lam in lambdas:
            x=[]
            for f in range(1,5):
                tr,va=fold!=f,fold==f
                p=fit(low[tr],low[va],hidden[tr],hidden[va],cats[tr],cats[va],yc[tr],lam,extra)
                _,t=center(yc[tr],yc[va],cats[tr],cats[va])
                x.extend((p-t)**2)
            errs.append(np.mean(x,axis=0))
        selected=np.array(lambdas)[np.argmin(errs,axis=0)]
        p=np.column_stack([fit(low,low1,hidden,hidden1,cats,ct,yc[:,j:j+1],lam,extra)[:,0] for j,lam in enumerate(selected)])
        predictions[name]=p
        report[name]=dict(lam=selected.tolist())
        for k,tgt in [('A',y[:,0]),('B',y[:,1]),('avg',y.mean(1))]:
            report[name][k]=metric(p,tgt,ct)[0]
    rng=np.random.default_rng(SEED)
    target=y.mean(1)
    base=rank_scores(predictions['baseline'],target,ct)
    better=rank_scores(predictions['with_entrance'],target,ct)
    d=better-base
    samples=rng.integers(len(d),size=(5000,len(d)))
    report['difference']=dict(mean=d.mean(0).tolist(),ci=np.quantile(d[samples].mean(1),[.025,.975],axis=0).T.tolist())
    for name,p in predictions.items():
        values=[]
        strata=[np.flatnonzero(ct==c) for c in np.unique(ct)]
        for _ in range(3000):
            perm=np.arange(len(p))
            for ix in strata:perm[ix]=rng.permutation(ix)
            values.append(rank_scores(p,target[perm],ct).mean(0))
        report[name]['avg']['p_upper']=((1+(np.array(values)>=rank_scores(p,target,ct).mean(0)-1e-10).sum(0))/3001).tolist()
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    s=dict(train=len(train),test=len(new),axes=['operation_mean','compose_minus_direct'],metrics=report,
           files={str(p.relative_to(ROOT.parent)):digest(p) for p in [V189/'recordings.json',V191/'recordings.json',
                             V81/'acoustic_style_features.json',V81/'features_sound.npz']},
           per_source=[dict(id=r['clip']['id'],category=r['category'],target=y[i].tolist(),
              predictions={k:v[i].tolist() for k,v in predictions.items()}) for i,r in enumerate(new)])
    with (ROOT/'summary.json').open('x') as fp:json.dump(s,fp,ensure_ascii=False,allow_nan=False,indent=2)
    print(report)

if __name__=='__main__':main()
