"""Match modalities on native and independently calibrated concept beliefs."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
def parent(v):
    return next(HERE.parent.glob(v+"_*"))
V46,V48,V51=map(parent,("v046","v057","v051"))
MODES=("sound","text","tts")


def interval(vals):
    rng=np.random.default_rng(20261210)
    ix=rng.integers(8,size=(2500,8))
    jx=rng.integers(12,size=(2500,12))
    kx=rng.integers(3,size=(2500,3))
    s=vals[ix[:,:,None,None],jx[:,None,:,None],kx[:,None,None,:]]
    n=np.isfinite(s[...,0]).sum(axis=(1,2,3))
    valid=n>0
    return np.quantile(np.nansum(s,axis=(1,2,3))[valid]/n[valid,None],[.025,.975],axis=0).tolist()


def main():
    probe=json.loads((V48/"summary.json").read_text())
    summary=json.loads((V51/"summary.json").read_text())
    qsets=json.loads((V46/"queries.json").read_text())
    probs={}
    vocab=probe["animals"]
    for scheme, record in probe["schemes"].items():
        for mi,mode in enumerate(MODES):
            for j,a in enumerate(vocab):
                for i,v in enumerate(record["probabilities"][mi][j],24):
                    probs.setdefault((a,i,mode),{})[scheme]=np.array(v)
    results={}
    native={}
    animals=sorted({r["a"] for r in summary["rows"]})
    for r in summary["rows"]:
        a,k,m=r["a"],r["i"],r["mode"]
        key=(a,k,m)
        results[key]=np.array(r["value"])[:,:,2]
        ans=json.loads((V46/"records"/(r["id"]+".json")).read_text())["answers"]
        qs=next(q for q in qsets.values() if q[0]["family"]=="rec" and a in q[0]["labels"])
        j=qs[0]["labels"].index(a)
        conf=[]
        for i in (0,1):
            z=ans[f"rec{i}"]
            conf.append([z["selected"][j],z["full"][j],z["logits"][j]-z["logits"][1-j]])
        hits=[ans[q["id"]]["selected"][q["gold"][a]] for q in qs if q.get("depth")==0]
        native[key]=(np.array(conf),np.mean([(float(x>.5)+.5*(x==.5)) for x in hits]))
    comparisons={}
    for left,right in itertools.combinations(MODES,2):
        block={}
        comparisons[f"{left}/{right}"]=block
        for tag in ("all","independent","both"):
            vals=np.full((8,12,3,4),np.nan)
            raw=[]
            for j,a in enumerate(animals):
                for i in range(24,36):
                    l,r=(a,i,left),(a,i,right)
                    x,y=[np.array([probs[k][w] for w in ("pooled","text_transfer")]) for k in (l,r)]
                    if tag!="all" and (np.min([x[:,vocab.index(a)],y[:,vocab.index(a)]])<.75 or np.max(abs(x-y).sum(axis=1)/2)>.05):
                        continue
                    x,y=native[l][0],native[r][0]
                    if tag=="both" and (min(x[:,0].min(),y[:,0].min())<.75 or (abs(x-y)>[.05,.05,1]).any()):
                        continue
                    vals[j,i-24]=results[r]-results[l]
                    raw.append(native[r][1]-native[l][1])
            complete=np.isfinite(vals[:,:,0,0])
            n=int(complete.sum())
            result=dict(n=n,classes=dict(zip(animals,complete.sum(axis=1).tolist())))
            if n:
                result.update(matched_v051_second_minus_first=np.nanmean(vals,axis=(0,1,2)).tolist(),
                              matched_ci=interval(vals),matched_v046_step0=float(np.mean(raw)))
            block[tag]=result
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    out=dict(model=probe["model"],seed=20261210,numpy=np.__version__,gate=summary["gate"],comparisons=comparisons,
             hashes={str(p):sha(p) for p in [Path(__file__),HERE/"protocol.md",V46/"complete.json",V48/"summary.json",V51/"summary.json"]})
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    for a,v in comparisons.items():
        print(a,{k:(r["n"],r.get("matched_v051_second_minus_first")) for k,r in v.items()})
if __name__=="__main__":
    main()
