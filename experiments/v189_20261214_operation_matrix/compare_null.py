"""Measure whether observed crossovers exceed those after shuffling repeat identities."""
from analyze import ROOT, read, save, np, SEED
from itertools import combinations

def check(rows,x,mode):
    labels=np.array([r['animal'] for r in rows])
    groups=[np.flatnonzero(labels==cat) for cat in np.unique(labels)]
    pairs=np.array([(i,j) for idx in groups for i,j in combinations(idx,2)])
    a,b=pairs.T
    sign=lambda z: np.where(z>=.25,1,np.where(z<=-.25,-1,0))
    bank0=sign(x[a,0]-x[b,0])
    bank1=sign(x[a,1]-x[b,1])
    def count(p,q):
        same=p*q==1
        return ((same&(p>0)).any(axis=-1)&(same&(p<0)).any(axis=-1)).sum(axis=-1)
    n=int(count(bank0,bank1))
    rng=np.random.default_rng(SEED)
    runs=[]
    for _ in range(2000):
        perm=np.arange(len(labels))
        for idx in groups:
            perm[idx]=rng.permutation(idx)
        runs.append(int(count(bank0,sign(x[perm[a],1]-x[perm[b],1]))))
    return dict(mode=mode,n=len(pairs),observed=n,shuffle_mean=float(np.mean(runs)),
                shuffle_interval=np.quantile(runs,[.025,.975]).tolist(),p_upper=(1+sum(v>=n for v in runs))/(1+len(runs)))

if __name__=='__main__':
    rows=[r for r in read(ROOT/'recordings.json') if r['mode']=='sound']
    restricted=read(ROOT/'restricted.json')
    out={}
    for mode in ['sound','high']:
        group=[r for r in rows if mode=='sound' or r['high']]
        x=np.asarray([r['margin'] for r in group]).mean((-1,-2))
        ops=restricted[mode]['ops']
        out[mode]=dict(all=check(group,x,mode),passed=check(group,x[:,:,ops],mode) if len(ops)>1 else None)
    print(out)
    save('crossing_null.json',out)
