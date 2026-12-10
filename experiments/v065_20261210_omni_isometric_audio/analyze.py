import json
from pathlib import Path
import sys
import numpy as np
from run import HERE,V64,ARMS
sys.path.insert(0,str(V64))
# Load the parent analysis under a distinct module name.
import importlib.util
spec=importlib.util.spec_from_file_location('crossmodal',V64/'analyze.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
from design import ANIMALS, SEED, sha, write


def intervals(delta,meta):
    rng=np.random.default_rng(SEED)
    groups=[]
    for a in ANIMALS:
        ids=sorted(set(r['source'] for r in meta if r['animal']==a))
        groups.append([np.array([i for i,r in enumerate(meta) if r['animal']==a and r['source']==s]) for s in ids])
    draws=[]
    for _ in range(6000):
        ix=np.concatenate([group[j] for group in groups for j in rng.integers(len(group),size=len(group))])
        ps=rng.integers(delta.shape[1],size=delta.shape[1])
        draws.append(delta[ix][:,ps].mean())
    return np.quantile(draws,[.00625,.99375]).tolist()


def main():
    meta,original,_,_,ctr=v.load()
    gate=v.gates(ctr)
    data={};reps={};delta=[];audits={m:[] for m in ARMS}
    for shard in range(3):
        d=HERE/f'shard{shard}'
        index=json.loads((d/'complete.json').read_text())['hashes']
        assert all(sha(d/k)==h for k,h in index.items())
    for i,r in enumerate(meta):
        d=HERE/f'shard{i%3}'
        recs=json.loads((d/(r['id']+'.json')).read_text())
        rep=np.load(d/(r['id']+'.npz'))
        for m in ARMS:
            data[i,m]=recs[m]
            reps[i,m]=rep[m].astype(float)
            audits[m].append(recs[m]['audit'])
        for k,ans in data[i,'identity']['answers'].items():
            delta.append(max(abs(np.array(ans['logits'])-original[i,'sound']['answers'][k]['logits'])))
    result=dict(max_identity_drift=max(delta),gate=gate)
    result['audit']={m:{k:[float(np.median([z[k] for z in zs])),float(max(z[k] for z in zs))] for k in zs[0]} for m,zs in audits.items()}
    result['match']={};counts={a:[] for a in ANIMALS}
    matched={}
    for i,r in enumerate(meta):
        p,ok,f,l=v.point(data[i,'identity'],r['animal'])
        n=0
        for m in ARMS:
            q,b,h,k=v.point(data[i,m],r['animal'])
            good=ok and b and np.max(abs(p-q).sum(1)/2)<=.05 and max(abs(f-h))<=.05 and max(abs(l-k))<=1
            matched[i,m]=bool(good);n+=int(good and m!='identity')
        if r['fold']>=4:counts[r['animal']].append(n)
    result['overlap']={a:sum(n>=2 for n in ns) for a,ns in counts.items()}
    test=[i for i,r in enumerate(meta) if r['fold']>=4]
    for m in ARMS:
        ix=[i for i in test if matched[i,m]]
        out=dict(n=len(ix))
        for family in v.FAMILIES:
            ps=[e for e in gate[family] if e>=4]
            if not ps:continue
            x=np.array([v.values(data[i,m],meta[i]['animal'],family,ps) for i in ix])
            y=np.array([v.values(data[i,'identity'],meta[i]['animal'],family,ps) for i in ix])
            out[family]=dict(arm=float(x.mean()),identity=float(y.mean()),paired_delta=float((x-y).mean())) if ix else None
        result['match'][m]=out
    result['selector']=v.select(meta,data,reps,tuple(ARMS),gate)
    for family,obj in result['selector'].items():
        if 'picks' not in obj:continue
        ps=obj['hold'];ms=list(ARMS)
        z=np.array([[v.values(data[i,m],meta[i]['animal'],family,ps) for m in ms] for i in test])
        chosen=obj['picks']['ridge_entry']
        x=np.array([z[j,ms.index(m)] for j,m in enumerate(chosen)])
        result['selector'][family].update(oracle_same_rules=float(z.mean(2).max(1).mean()),
            tied_all=int(np.sum(np.ptp(z.mean(2),axis=1)==0)),
            confidence_matched_selected=sum(matched[i,m] for i,m in zip(test,chosen)),
            simultaneous_fixed=intervals(x-z[:,ms.index(obj['fixed'])],[meta[i] for i in test]),
            simultaneous_identity=intervals(x-z[:,0],[meta[i] for i in test]))
        keep=[j for j,(i,m) in enumerate(zip(test,chosen)) if matched[i,m] and matched[i,obj['fixed']]]
        obj['strict_selection']=dict(n=len(keep),selected=float(x[keep].mean()) if keep else None,
                     identity=float(z[keep,0].mean()) if keep else None,fixed=float(z[keep,ms.index(obj['fixed'])].mean()) if keep else None)
    write(HERE/'summary.json',result)
if __name__=='__main__':main()
