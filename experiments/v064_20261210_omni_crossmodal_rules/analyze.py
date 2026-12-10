"""Score native decisions and prospectively specified selectors on source-held folds."""
from itertools import combinations
import json
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import Ridge
from design import ANIMALS, MODES, HERE, SEED, questions, sha, write

FAMILIES=('chain','set')
Q={q['id']:q for q in questions()}


def rec(row):
    answers=[row['answers'][f'r{i}'] for i in (0,1)]
    logits=np.array([r['logits'] for r in answers])
    return logits,softmax(logits,axis=1),np.array([r['full'] for r in answers])


def point(row,a):
    l,p,f=rec(row)
    n=ANIMALS.index(a)
    other=np.arange(4)!=n
    return p,p[:,n].min()>=.75,f[:,n],l[:,n]-np.logaddexp.reduce(l[:,other],axis=1)


def features(row,entry):
    _,p,f=rec(row)
    conf=np.r_[p.max(1),(-p*np.log(p.clip(1e-12))).sum(1),f.max(1),np.log1p(row['tokens'])]
    return conf,entry.astype(float)/max(np.linalg.norm(entry.astype(float)),1e-8)


def values(row,a,family,programs):
    out=[]
    for e in programs:
        sides=[]
        for inv in (0,1):
            key=f'{family}_{e}_{inv}'
            a0,a1=row['answers'][key]['logits']
            s=(a0-a1)*(-1)**Q[key]['gold'][a]
            sides.append((np.sign(s)+1)/2)
        out.append(np.mean(sides))
    return np.array(out)


def gates(controls):
    return {f:[e for e in range(8) if np.mean([values(controls[a],a,f,[e])[0] for a in ANIMALS])>=.90] for f in FAMILIES}


def paired_ci(delta, meta, iterations=3000):
    # Stratified by species; sample source recordings and rule programs with replacement.
    rng=np.random.default_rng(SEED)
    groups=[]
    for a in ANIMALS:
        ids=sorted(set(r['source'] for r in meta if r['animal']==a))
        groups.append([np.array([i for i,r in enumerate(meta) if r['animal']==a and r['source']==g]) for g in ids])
    samples=[]
    for _ in range(iterations):
        ix=np.concatenate([v[j] for v in groups for j in rng.integers(len(v),size=len(v))])
        ps=rng.integers(delta.shape[1],size=delta.shape[1])
        samples.append(delta[ix][:,ps].mean())
    return np.quantile(samples,[.025,.975]).tolist()


def select(meta, data, reps, modes, gate):
    out={}
    train=np.array([r['fold']<=2 for r in meta]);test=np.array([r['fold']>=4 for r in meta])
    conf,hidden=map(np.stack,zip(*(features(data[i,m],reps[i,m]) for i in range(len(meta)) for m in modes)))
    conf=conf.reshape(len(meta),len(modes),-1);hidden=hidden.reshape(len(meta),len(modes),-1)
    norm=conf[train].reshape(-1,conf.shape[-1]).std(0).clip(1e-5)
    base=(conf-conf[train].mean(axis=(0,1)))/norm
    for family in FAMILIES:
        dev=[e for e in gate[family] if e<4];hold=[e for e in gate[family] if e>=4]
        if not dev or not hold:
            out[family]=dict(dev=dev,hold=hold,status='control failed');continue
        y=np.array([[values(data[i,m],r['animal'],family,dev).mean() for m in modes] for i,r in enumerate(meta) if train[i]])
        z=np.array([[values(data[i,m],r['animal'],family,hold) for m in modes] for i,r in enumerate(meta) if test[i]])
        fixed=y.mean(0).argmax()
        picks=dict(fixed=np.full(len(z),fixed),identity=np.zeros(len(z),int),confidence=conf[test,:,0:2].mean(2).argmax(1))
        for label,x in [('ridge_confidence_length',base),('ridge_entry',np.concatenate((base,hidden),axis=2))]:
            xt=x[train];yt=y-y.mean(axis=1,keepdims=True)
            reg=Ridge(alpha=10,solver='lsqr',tol=1e-8).fit((xt-xt.mean(1,keepdims=True)).reshape(-1,xt.shape[-1]),yt.ravel())
            scores=reg.predict(x[test].reshape(-1,x.shape[-1])).reshape(len(z),len(modes))
            picks[label]=scores.argmax(1)
        rows=np.arange(len(z))
        final=z[rows,picks['ridge_entry']]
        ref=z[:,fixed];identity=z[:,0]
        stats={key:float(z[rows,p].mean()) for key,p in picks.items()}
        test_meta=[r for r,t in zip(meta,test) if t]
        out[family]=dict(dev=dev,hold=hold,eligible=len(hold)>=2,fixed=modes[fixed],scores=stats,
                         per_mode=dict(zip(modes,z.mean(axis=(0,2)).tolist())),random=float(z.mean()),
                         difference_fixed=float((final-ref).mean()),ci_fixed=paired_ci(final-ref,test_meta),
                         difference_identity=float((final-identity).mean()),ci_identity=paired_ci(final-identity,test_meta),
                         picks={key:[modes[i] for i in p] for key,p in picks.items()},ids=[r['id'] for r in test_meta])
    return out


def load():
    meta=json.loads((HERE/'manifest.json').read_text())
    data={};features_={};anchors={}
    for shard in range(3):
        directory=HERE/f'shard{shard}'
        index=json.loads((directory/'complete.json').read_text())['files']
        assert all(sha(directory/name)==digest for name,digest in index.items())
    for i,r in enumerate(meta):
        directory=HERE/f'shard{i%3}'
        for m in MODES:
            p=directory/(r['id']+'_'+m)
            data[i,m]=json.loads(p.with_suffix('.json').read_text())
            feature=np.load(p.with_suffix('.npz'))
            features_[i,m]=feature['entry'];anchors[i,m]=feature['anchor']
    ctr={a:json.loads((HERE/'shard0'/f'named_{a}_text.json').read_text()) for a in ANIMALS}
    return meta,data,features_,anchors,ctr


def main():
    meta,data,entry,anchor,ctr=load()
    gate=gates(ctr);out=dict(gate=gate,recognition={},matched={},all_programs={},retrieval={},distances={})
    fit=np.array([r['fold']<=2 for r in meta]);test=np.array([r['fold']>=4 for r in meta])
    labels=np.array([ANIMALS.index(r['animal']) for r in meta])
    for tag,reps in [('entry',entry),('anchor',anchor)]:
        z={m:np.stack([reps[i,m] for i in range(len(meta))]).astype(float) for m in MODES}
        centers={m:np.stack([v[fit&(labels==c)].mean(0) for c in range(4)]) for m,v in z.items()}
        out['retrieval'][tag]={};out['distances'][tag]={}
        for m in MODES:
            x=z[m][test]-z[m][fit].mean(0)
            out['retrieval'][tag][m]={}
            for target in MODES:
                c=centers[target]-z[target][fit].mean(0)
                similarity=(x@c.T)/(np.linalg.norm(x,axis=1)[:,None]*np.linalg.norm(c,axis=1)[None,:]).clip(1e-12)
                out['retrieval'][tag][m][target]=float((similarity.argmax(1)==labels[test]).mean())
            out['distances'][tag][m]=float(np.linalg.norm(z[m][test]-z['text'][test],axis=1).mean())
    for m in MODES:
        cases=[i for i in range(len(meta)) if test[i]]
        out['recognition'][m]=sum(point(data[i,m],meta[i]['animal'])[1] for i in cases).item()
        out['all_programs'][m]={f:float(np.mean([values(data[i,m],meta[i]['animal'],f,range(4,8)) for i in cases])) for f in FAMILIES}
    for left,right in combinations(MODES,2):
        rows={'all':[],'recognized':[],'strict':[]}
        for i,r in enumerate(meta):
            if not test[i]:continue
            p,ok,f,l=point(data[i,left],r['animal']);q,ok2,h,k=point(data[i,right],r['animal'])
            rows['all'].append(i)
            if ok and ok2:
                rows['recognized'].append(i)
                if np.max(abs(p-q).sum(1)/2)<=.05 and max(abs(f-h))<=.05 and max(abs(l-k))<=1:rows['strict'].append(i)
        out['matched'][left+'/'+right]={}
        for tag,ix in rows.items():
            eff={}
            for family in FAMILIES:
                hold=[e for e in gate[family] if e>=4]
                if not ix or not hold:continue
                eff[family]=float(np.mean([values(data[i,right],meta[i]['animal'],family,hold)-values(data[i,left],meta[i]['animal'],family,hold) for i in ix]))
            out['matched'][left+'/'+right][tag]=dict(n=len(ix),second_minus_first=eff)
    out['selector']={k:select(meta,data,entry,m,gate) for k,m in [('five',MODES),('natural',MODES[:2])]}
    out['blank']={m:{f:float(np.mean([values(json.loads((HERE/'shard0'/f'blank_{m}.json').read_text()),a,f,range(4,8)) for a in ANIMALS])) for f in FAMILIES} for m in ('text','white','silence')}
    write(HERE/'summary.json',out)
if __name__=='__main__':main()
