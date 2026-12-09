import argparse
import json
from pathlib import Path

import numpy as np

from tasks import PAIRS,DEPTHS

HERE=Path(__file__).resolve().parent
MODES=("sound","text","tts")
SEED=20261210
METRICS=("hit","mass","transport_mass","modular_mass","given_initial_mass","given_last_input_mass","complement_both")


def load(marker):
    from hashlib import sha256
    path=HERE/(marker+".json")
    records={}
    for name,digest in json.loads(path.read_text())["records"].items():
        raw=(HERE/"records"/name).read_bytes()
        assert sha256(raw).hexdigest()==digest
        row=json.loads(raw)
        records[row["id"]]=row
    return records


def hit(p):
    return float(p>.5)+.5*(p==.5)


def repetition_columns(entry, queries, concept, pair, kernels):
    answers=entry["answers"]
    rec=np.mean([answers[f"rec{i}"]["selected"] for i in range(2)],axis=0)
    columns={}
    for q in queries:
        if q["family"]!="direct":
            continue
        d=q["depth"]
        ep=q["ep"]
        sw=q["swap"]
        gold=q["gold"][concept]
        pd=np.array(answers[q["id"]]["selected"])
        transport=sum(p for a,p in zip(pair,rec) if q["gold"][a]==gold)
        s0=np.array(answers[f"direct_{ep}_{sw}_0"]["selected"])
        known=np.eye(2)[q["start"][concept]]
        oracle_last=1.
        for step in range(d):
            matrix=kernels[ep,step]
            s0=s0@matrix
            known=known@matrix
            true_before=q["start"][concept]^(sum(q["flips"][:step])%2)
            oracle_last=matrix[true_before, gold]
        columns[ep,sw,d]=[hit(pd[gold]),pd[gold],transport,s0[gold],known[gold],oracle_last]
    return np.array([[np.mean([columns[ep,sw,d] for sw in range(2)],axis=0).tolist()
                      +[columns[ep,0,d][0]*columns[ep,1,d][0]] for d in DEPTHS] for ep in range(4)])


def recognition(entry,other):
    ans=entry["answers"]
    # The selected answer probability has shape (two probes, two classes).
    return np.array([[a["selected"][other],a["full"][other],
                      a["logits"][other]-a["logits"][1-other]]
                     for a in [ans["rec0"],ans["rec1"]]])


def describe(data):
    x=np.stack(data)
    mean=x.mean(axis=(0,1))
    mass=mean[:,1]
    denom=mass[0]-.5
    rho=float(np.clip((mass[1]-.5)/denom,-1.,1.)) if abs(denom)>1e-6 else None
    model=[float(.5+denom*rho**d) for d in DEPTHS] if rho is not None else None
    return dict(n=len(x),values={m:mean[:,i].tolist() for i,m in enumerate(METRICS)},
                rho=rho,factor_model_mass=model,
                factor_model_residual=(mass-np.array(model)).tolist() if model else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only",action="store_true")
    args=parser.parse_args()
    records=load("controls" if args.controls_only else "complete")
    qs=json.loads((HERE/"queries.json").read_text())
    kernels=np.array([[[
        records["kernels"]["answers"][f"kernel_{i}_{j}_{b}"]["selected"]
        for b in range(2)] for j in range(4)] for i in range(4)])
    out=dict(depths=DEPTHS,kernel_accuracy=0.,controls={},gate={},modes={})
    out["kernel_accuracy"]=float(np.mean([
        hit(kernels[q["ep"],q["step"],q["bit"],q["gold"]]) for q in qs["kernels"]]))
    for j,pair in enumerate(PAIRS):
        for a in pair:
            fn=lambda k:repetition_columns(records[k],qs[str(j)],a,pair,kernels)
            out["controls"][a]=describe([fn(f"control_{a}_{i}") for i in (0,1)])
        out["controls"][f"blank_{j}"]=describe([
            repetition_columns(records[f"blank_{j}_{i}"],qs[str(j)],a,pair,kernels)
            for i in (0,1) for a in pair])
    out["gate"]={str(d):all(out["controls"][a]["values"]["hit"][k]>=.8 for p in PAIRS for a in p)
                 for k,d in enumerate(DEPTHS)}
    for a,value in out["controls"].items():
        print(a,value["values"]["hit"])
    print("gate",out["gate"],"kernel",out["kernel_accuracy"])
    if not args.controls_only:
        rows={}
        conf={}
        for j,pair in enumerate(PAIRS):
            for a in pair:
                for i in range(18,36):
                    for m in MODES:
                        key=(a,i,m)
                        r=records[f"{a}_{i:02}_{m}"]
                        rows[key]=repetition_columns(r,qs[str(j)],a,pair,kernels)
                        conf[key]=recognition(r,pair.index(a))
        for mode in MODES:
            out["modes"][mode]=describe([v for k,v in rows.items() if k[2]==mode])
        out["by_species"]={a:{m:describe([v for k,v in rows.items() if k[0]==a and k[2]==m])
                                for m in MODES} for p in PAIRS for a in p}
        out["comparisons"]={}
        for a,b in (("text","sound"),("tts","sound"),("text","tts")):
            def recognized(a,b):
                return min(a[:,0].min(),b[:,0].min())>=.75
            def strict(a,b):
                return recognized(a,b) and (np.abs(a-b)<=np.array([.05,.05,1])).all()
            compare={}
            out["comparisons"][f"{a}/{b}"]=compare
            for tag,fn in (("all",lambda x,y:True),("recognized",recognized),("strict",strict)):
                subjects=[(s,i) for s,i,m in rows if m==a and fn(conf[s,i,a],conf[s,i,b])]
                if not subjects:
                    compare[tag]=dict(n=0)
                    continue
                v=np.stack([rows[s,i,a]-rows[s,i,b] for s,i in subjects])
                mean=v.mean(axis=(0,1))
                # Keep template- and species-specific observations clustered, with shared draws across depths.
                counts=np.zeros((8,18))
                sums=np.zeros((8,18,4,4,len(METRICS)))
                a_idx={k:i for i,k in enumerate(s for p in PAIRS for s in p)}
                for (s,i),item in zip(subjects,v):
                    counts[a_idx[s],i-18]=1
                    sums[a_idx[s],i-18]=item
                rng=np.random.default_rng(SEED)
                ix=rng.integers(8,size=(2500,8))
                jx=rng.integers(18,size=(2500,18))
                qx=rng.integers(4,size=(2500,4))
                amt=counts[ix[:,:,None],jx[:,None,:]].sum(axis=(1,2))
                totals=sums[ix[:,:,None],jx[:,None,:]].sum(axis=(1,2))
                labels=np.arange(len(amt))[:,None]
                boot=totals[labels,qx].mean(axis=1)[amt>0]/amt[amt>0,None,None]
                compare[tag]=dict(n=len(subjects),species={s:sum(t==s for t,_ in subjects) for s in a_idx},
                                  differences={m:mean[:,i].tolist() for i,m in enumerate(METRICS)},
                                  hit_interval=np.quantile(boot[:,:,0],[.025,.975],axis=0).tolist(),
                                  gap_growth=(mean[:,0]-mean[0,0]).tolist(),
                                  gap_growth_interval=np.quantile(boot[:,:,0]-boot[:,0,0,None],[.025,.975],axis=0).tolist())
        for m,r in out["modes"].items():
            print(m,r["values"])
        for k,v in out["comparisons"].items():
            print(k,{n:(e["n"],e.get("differences",{}).get("hit")) for n,e in v.items()})
    name="controls_summary.json" if args.controls_only else "summary.json"
    (HERE/name).write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
