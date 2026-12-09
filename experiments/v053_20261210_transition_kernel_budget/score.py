"""Fit calibrated local kernels on dev rules and compose the held-out kernels."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

HERE=Path(__file__).resolve().parent
V46=next(HERE.parent.glob("v046_*"))
V51=next(HERE.parent.glob("v051_*"))
sys.path.insert(0,str(V46))
from tasks import PAIRS,DEPTHS


def outcome(p):
    return float(p>.5)+.5*(p==.5)


def main():
    qs=json.loads((HERE/"queries.json").read_text())
    data={r["id"]:r["answers"] for r in json.loads((HERE/"records.json").read_text())}
    index={(q["stage"],q["ep"],q["step"],q["swap"],q["inverse"]):q for q in qs}
    def margin(name,query):
        a,b=data[name][query["id"]]["logits"]
        return a-b
    def sym(stage,ep,step,sw,name):
        return (margin(name,index[stage,ep,step,sw,0])-margin(name,index[stage,ep,step,sw,1]))/2
    def goodness(stage,ep,step,side):
        base=index[stage,ep,step,0,0]
        word=base["source"][side]
        expected=side^base["flip"]
        contrasts=[]
        raw=[]
        for sw in (0,1):
            for inv in (0,1):
                q=index[stage,ep,step,sw,inv]
                raw.append(outcome(expit(margin(word,q)*(-1)**(expected^sw^inv))))
            prior=np.mean([sym(stage,ep,step,sw,b) for b in ("blank0","blank1")])
            contrasts.append((sym(stage,ep,step,sw,word)-prior)*(-1)**(expected^sw))
        return float(np.mean(contrasts)),float(np.mean(raw)),expected
    empirical={}
    for stage,n in (("dev",4),("test",3)):
        empirical[stage]=[[[goodness(stage,e,t,i) for i in (0,1)] for t in range(4)] for e in range(n)]
    dev=np.array(empirical["dev"])[...,0]
    tau=np.exp(minimize_scalar(lambda x:np.mean(np.logaddexp(0,-dev/np.exp(x))),bounds=(-3,4),method="bounded").x)
    metrics={}
    products={}
    for stage in ("dev","test"):
        raw=np.array(empirical[stage])
        p=expit(raw[...,0]/tau)
        kernels=np.where(raw[...,2]==0,p,1-p)
        matrices=np.stack([kernels,1-kernels],axis=-1)
        metrics[stage]=dict(raw_hit=float(raw[...,1].mean()),corrected_hit=float(np.mean((p>.5)+.5*(p==.5))),
                            corrected_mass=float(p.mean()),kernels=matrices.tolist())
        products[stage]={}
        for depth in DEPTHS:
            compiled=[]
            for seq in matrices:
                before=np.eye(2)
                for m in seq[:depth]:
                    before=before@m
                compiled.append(before)
            products[stage][depth]=np.asarray(compiled)
    report=dict(temperature=float(tau),kernels=metrics,depths=DEPTHS)
    print("kernel controls",[(k,{a:b for a,b in x.items() if a!="kernels"}) for k,x in metrics.items()])
    if not (V51/"complete.json").exists() or not (V46/"complete.json").exists():
        (HERE/"kernel_summary.json").write_text(json.dumps(report,indent=2)+"\n")
        return
    q51=json.loads((V51/"queries.json").read_text())
    modes={}
    for m in ("sound","text","tts"):
        sample=[]
        for j,pair in enumerate(PAIRS):
            query={(q["ep"],q["swap"],q["depth"],q["inverse"]):q for q in q51[str(j)]}
            def logit(rec,ep,sw,d,rev):
                x=rec["answers"][query[ep,sw,d,rev]["id"]]["logits"]
                return x[0]-x[1]
            bl=[json.loads((V51/"records"/f"blank_{j}_{i}.json").read_text()) for i in (0,1)]
            for a in pair:
                for i in range(24,36):
                    key=f"{a}_{i:02}_{m}"
                    r=json.loads((V51/"records"/(key+".json")).read_text())
                    older=json.loads((V46/"records"/(key+".json")).read_text())
                    prior=np.mean([older["answers"][f"rec{n}"]["selected"][pair.index(a)] for n in (0,1)])
                    vals=[]
                    for ep in range(3):
                        # Estimate alpha for the canonical starting bit (mapping swap=0).
                        s0=query[ep,0,0,0]["gold"][a]
                        margins=[]
                        for sw in (0,1):
                            def loc(name):
                                return (logit(name,ep,sw,0,0)-logit(name,ep,sw,0,1))/2
                            margins.append((loc(r)-np.mean([loc(x) for x in bl]))*(-1)**sw)
                        pred=int(np.mean(margins)<0)
                        init=np.eye(2)[pred] if np.mean(margins)!=0 else np.full(2,.5)
                        results=[]
                        for d in DEPTHS:
                            gold=query[ep,0,d,0]["gold"][a]
                            mat=products["test"][d][ep]
                            results.append([float((init@mat)[gold]),float((np.eye(2)[s0]@mat)[gold]),
                                            prior,outcome(float((init@mat)[gold]))])
                        vals.append(results)
                    sample.append(vals)
        modes[m]=np.mean(sample,axis=(0,1)).tolist()
    report["values"]=("inferred_initial_mass","given_initial_mass","exact_transport_recognition_mass","inferred_initial_hit")
    report["modes"]=modes
    (HERE/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("values",modes)
if __name__=="__main__":
    main()
