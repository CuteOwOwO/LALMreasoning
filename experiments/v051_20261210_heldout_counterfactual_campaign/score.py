"""Estimate raw and counterfactual answer accuracy for held-out rules."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tasks import PAIRS,DEPTHS

HERE=Path(__file__).resolve().parent
METRICS=("raw","order_pair","corrected_pair")


def sign(p):
    return float(p>0)+.5*(p==0)


def score(data,queries,pair,blank,concept):
    lookup={(q["ep"],q["swap"],q["depth"],q["inverse"]):q for q in queries}
    def margin(r,ep,sw,d,v):
        q=lookup[ep,sw,d,v]
        a,b=r["answers"][q["id"]]["logits"]
        return a-b
    def sym(r,ep,sw,d):
        return (margin(r,ep,sw,d,0)-margin(r,ep,sw,d,1))/2
    result=np.empty((3,4,3))
    for ep in range(3):
        for k,d in enumerate(DEPTHS):
            raw=[]
            antisym=[]
            centered=[]
            for sw in (0,1):
                gold=lookup[ep,sw,d,0]["gold"][concept]
                s=(-1)**gold
                raw.extend(sign(margin(data,ep,sw,d,v)*s*(-1)**v) for v in (0,1))
                x=sym(data,ep,sw,d)
                y=np.mean([sym(b,ep,sw,d) for b in blank])
                antisym.append(x*s)
                centered.append((x-y)*s)
            result[ep,k]=[np.mean(raw),sign(np.mean(antisym)),sign(np.mean(centered))]
    return result


def main():
    from hashlib import sha256
    marker="complete" if (HERE/"complete.json").exists() else "controls"
    records={}
    checks=json.loads((HERE/(marker+".json")).read_text())["records"]
    for name,digest in checks.items():
        raw=(HERE/"records"/name).read_bytes()
        assert sha256(raw).hexdigest()==digest
        r=json.loads(raw)
        records[r["id"]]=r
    tasks=json.loads((HERE/"queries.json").read_text())
    known={}
    values=defaultdict(list)
    rows=[]
    for j,pair in enumerate(PAIRS):
        qs=tasks[str(j)]
        blank=[records[f"blank_{j}_{i}"] for i in (0,1)]
        for a in pair:
            control=[score(records[f"control_{a}_{i}"],qs,pair,blank,a) for i in (0,1)]
            known[a]=np.mean(control,axis=(0,1)).tolist()
            for mode in ("sound","text","tts"):
                for i in range(24,36):
                    ident=f"{a}_{i:02}_{mode}"
                    if ident in records:
                        res=score(records[ident],qs,pair,blank,a)
                        values[mode].append(res)
                        rows.append(dict(id=ident,a=a,i=i,mode=mode,value=res.tolist()))
    min_control=np.min(list(known.values()),axis=0)
    out=dict(depths=DEPTHS,metrics=METRICS,controls=known,gate=(min_control>=.8).tolist(),
             min_control=min_control.tolist(),results={m:np.mean(v,axis=(0,1)).tolist() for m,v in values.items()},
             rows=rows)
    if rows:
        rng=np.random.default_rng(20261210)
        s=rng.integers(8,size=(2500,8))
        t=rng.integers(12,size=(2500,12))
        q=rng.integers(3,size=(2500,3))
        index={a:i for i,a in enumerate(a for p in PAIRS for a in p)}
        effects={}
        for a,b in (("text","sound"),("tts","sound"),("text","tts")):
            cube=[]
            for mode in (a,b):
                x=np.empty((8,12,3,4,3))
                for r in rows:
                    if r["mode"]==mode:
                        x[index[r["a"]],r["i"]-24]=r["value"]
                cube.append(x)
            d=cube[0]-cube[1]
            batch=d[s[:,:,None,None],t[:,None,:,None],q[:,None,None,:]].mean(axis=(1,2,3))
            effects[f"{a}/{b}"]=np.quantile(batch,[.025,.975],axis=0).tolist()
        out["differences_ci"]=effects
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print("min control",out["min_control"])
    print("results",out["results"])

if __name__=="__main__":
    main()
