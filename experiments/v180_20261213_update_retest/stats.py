"""Frozen endpoints in PLAN.md. CIs conditional on the six species, resampling independent sources."""
from build import ROOT,json,SEED
from audit81 import write_once
import numpy as np
import sys,platform

N=5000
BASE=['old_rec','R0','CS']
KEYS=['Rbase','A0','Abase','B0','Bbase']+[k+m for k in 'ABC' for m in ('agree','conflict','both','S','conflictmargin')]

def vec(rows,key):
    return np.asarray([r[key] for r in rows],float)

def mean_scores(rows):
    return {k:float(vec(rows,k).mean()) for k in KEYS}

def grouping(rows):
    g=np.array([r['animal'] for r in rows])
    return {c:np.flatnonzero(g==c) for c in sorted(set(g.tolist()))}

def center(x,groups):
    x=x.copy()
    for ix in groups.values():
        x[...,ix]-=x[...,ix].mean(-1,keepdims=True)
    return x

def partial(z,groups):
    centered=center(z,groups)
    if len(centered)==2:
        return centered
    x=centered[2:].T
    y=centered[:2].T
    return (y-x@np.linalg.lstsq(x,y,rcond=None)[0]).T

def corr(a,b):
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denom) if denom>1e-12 else None

def describe(rows,first='AS',second='BS',controls=(),boot=False):
    groups=grouping(rows)
    z=np.stack([vec(rows,key) for key in [first,second,*controls]])
    raw=partial(z,groups)
    x,y=raw
    r=corr(x,y)
    per={}
    total=same=ties=0
    for c,ix in groups.items():
        if len(ix)<2:
            continue
        i,j=np.triu_indices(len(ix),1)
        prod=(x[ix[i]]-x[ix[j]])*(y[ix[i]]-y[ix[j]])
        pos=int((prod>0).sum())
        zero=int((prod==0).sum())
        total+=len(prod)
        same+=pos
        ties+=zero
        per[c]=dict(n=len(ix),r=corr(x[ix],y[ix]),concordance=(pos+zero*.5)/len(prod),
                    omit_r=corr(*partial(z,{k:g for k,g in groups.items() if k!=c})[:,np.setdiff1d(np.arange(len(rows)),ix)]) if not controls else None)
    out=dict(n=len(rows),r=r,by_animal=per,pairs=total,concordant=same,ties=ties,
             concordance=(same+ties*.5)/total if total else None,
             positive=sum((p['r'] or 0)>0 for p in per.values()),controls=list(controls))
    if not boot or r is None:
        return out
    rng=np.random.default_rng(SEED)
    sizes=[len(ix) for ix in groups.values()]
    ends=np.cumsum([0]+sizes)
    gr={k:np.arange(ends[i],ends[i+1]) for i,k in enumerate(groups)}
    ix=np.concatenate([rng.choice(a,size=(N,len(a)),replace=True) for a in groups.values()],axis=1)
    if controls:
        rawcorr=[corr(*partial(z[:,j],gr)) for j in ix]
        boot_r=[v for v in rawcorr if v is not None]
    else:
        a,b=center(z[:,ix],gr)
        denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        keep=denom>1e-12
        boot_r=(a*b).sum(1)[keep]/denom[keep]
    if len(boot_r):
        out.update(ci=np.quantile(boot_r,[.025,.975]).tolist(),draws=len(boot_r))
    if not controls:
        permuted=np.tile(y,(N,1))
        for a in groups.values():
            permuted[:,a]=rng.permuted(permuted[:,a],axis=1)
        observed=x@y
        out.update(p=(1+int(((permuted@x)>=observed-1e-10).sum()))/(N+1))
    return out


def report(rows,full):
    data={mode:[r for r in rows if r['mode']==mode] for mode in ('text','sound','mute')}
    mu={k:mean_scores(v) for k,v in data.items()}
    sounds=data['sound']
    assert len(sounds)==len(set(r['source'] for r in sounds))==154
    assert len(data['text'])==len(data['mute'])==6
    high=[r for r in sounds if r['old_min']>=np.log(9) and r['Rbase']==1]
    new=[r for r in sounds if not r['seen']]
    a=mu['sound']
    t=mu['text']
    controls=dict(identity=a['Rbase']>=.8,prior=min(a['Abase'],a['Bbase'])>=.75,
                  familiar=min(t['Aagree'],t['Bagree'])>=.90,
                  shift=min(t['AS'],t['BS'])>0,mastery=min(t['Aboth'],t['Bboth'])>=.5,
                  mute=all(abs(mu['mute'][k+'S'])<1e-8 for k in 'ABC'))
    out=dict(means=mu,checks=controls,invalid=sum(r['invalid'] for r in rows if r['mode']!='mute' or r['animal'] in ['dog','cow','pig']),
             ties=sum(r['ties'] for r in rows if r['mode']!='mute' or r['animal'] in ['dog','cow','pig']),
             species={s:mean_scores([sounds[i] for i in ix]) for s,ix in grouping(sounds).items()})
    for key,subset in [('primary',sounds),('high',high),('unseen179',new)]:
        out[key]=describe(subset,boot=full)
    out['residual']=describe(sounds,controls=BASE,boot=full)
    for k,m,n in [('accuracy','Aconflict','Bconflict'),('margin','Aconflictmargin','Bconflictmargin'),
                  ('joint','Aboth','Bboth'),('order_A','A0S','A1S'),('order_B','B0S','B1S'),
                  ('prior','A0','B0'),('neutral_A','AS','CS'),('neutral_B','BS','CS')]:
        out[k]=describe(sounds,m,n,boot=full and k in ('accuracy','joint','margin'))
    if full:
        p=out['primary']
        out['retest_threshold']=bool(p['r'] is not None and p['r']>=.3 and p['ci'][0]>0 and p['p']<.05 and p['positive']>=4)
        r=out['residual']
        out['residual_threshold']=bool(r['r'] is not None and r['r']>=.3 and r['ci'][0]>0)
    return out

def test():
    rng=np.random.default_rng(SEED)
    rows=[dict(animal=a,AS=float(i+1000*j),BS=float(3*i-100*j),CS=float(rng.normal())) for j,a in enumerate('abc') for i in range(12)]
    assert abs(describe(rows)['r']-1)<1e-8
    assert describe(rows,controls=['AS'])['r'] is None
    for r in rows:
        r['BS']*=-1
    assert describe(rows)['concordance']==0
    assert abs(describe(rows,controls=['CS'])['r']+1)<1e-8
    for r in rows:
        r['BS']=1.
    assert describe(rows,boot=True)['r'] is None and describe(rows)['concordance']==.5
    print('passed centering, residualization, reverse, ties, degenerate tests')

if __name__=='__main__':
    test()
    if sys.argv[1]=='full':
        source=json.loads((ROOT/'recordings.json').read_bytes())
        result=dict(numpy=np.__version__,python=platform.python_version(),seed=SEED,reps=N)
        for prec in ('fp','bf'):
            d=result[prec]=report(source[prec],prec=='fp')
            print(prec,d['checks'],d['means'])
            for k in ['primary','high','unseen179','residual','accuracy','margin','joint','order_A','order_B','prior','neutral_A','neutral_B']:
                print(k,{t:v for t,v in d[k].items() if t!='by_animal'})
            print(d['primary']['by_animal'])
        write_once('summary.json',result)
