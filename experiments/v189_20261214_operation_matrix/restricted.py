"""Repeatability and matched comparisons limited to operations with working text."""
from analyze import ROOT, read, save, reliability, crossings, np

def main():
    rows=read(ROOT/'recordings.json')
    summary=read(ROOT/'summary.json')
    text=np.array(summary['text']['accuracy']).mean(-1)
    per=np.array(list(summary['text']['by_pair'].values())).mean(-1)
    good=np.flatnonzero((text>=.8).all(0)&((per>=.75).sum(0)>=5).all(0))
    result={}
    for mode in ['sound','high']:
        trials=[r for r in rows if r['mode']=='sound' and (mode=='sound' or r['high'])]
        cat=np.array([r['animal'] for r in trials])
        x=np.array([r['margin'] for r in trials]).mean((-1,-2))[:,:,good]
        result[mode]=dict(ops=good.tolist(),n=len(x),base=reliability(x,cat,False),
                          interaction=reliability(x,cat,True),crossings=crossings(x,trials))
        print(mode,good.tolist(),result[mode]['interaction'],result[mode]['crossings']['crossings'])
    save('restricted.json',result)
if __name__=='__main__':main()
