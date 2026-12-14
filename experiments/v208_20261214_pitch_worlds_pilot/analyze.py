"""Evaluate the sealed additive predictions with source-clustered resampling."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

TOK_A,TOK_B=32,33
METHODS=("pred","q_only","m_only","stronger","d0")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def key(x):
    return tuple(x[k] for k in ("source","order","mapping","q","m"))


def angle(d,obs):
    return d*((-1)**(obs["order"]+obs["mapping"]))


def measure(rows,boot_seed):
    sources=sorted({x["source"] for x in rows})
    source_index={s:i for i,s in enumerate(sources)}
    if not rows:
        return {"n":0}
    y=np.array([x["d"] for x in rows])
    pred={k:np.array([x[k] for x in rows]) for k in METHODS}
    error={k:(v-y)**2 for k,v in pred.items()}
    top=np.array([x["top"] for x in rows])
    x0={k:np.where(v>0,TOK_A,np.where(v<0,TOK_B,-1)) for k,v in pred.items()}
    out=dict(n=len(rows),sources=len(sources),non_ab=int(np.sum((top!=TOK_A)&(top!=TOK_B))),
        methods={k:dict(rmse=float(np.sqrt(error[k].mean())),mae=float(np.abs(pred[k]-y).mean()),
                        top_matches=int(np.sum(x0[k]==top)),rank_matches=int(np.sum(np.sign(pred[k])==np.sign(y))))
                 for k in METHODS})
    diff=np.stack([error["pred"]-error[k] for k in METHODS[1:]],axis=1)
    indices=np.array([source_index[x["source"]] for x in rows])
    sums=np.zeros((len(sources),4))
    np.add.at(sums,indices,diff)
    counts=np.bincount(indices)
    boot=np.random.default_rng(boot_seed).integers(0,len(sources),(2000,len(sources)))
    means=sums[boot].sum(1)/counts[boot].sum(1)[:,None]
    out["mse_diffs"]={k:dict(mean=float(diff[:,i].mean()),ci=np.quantile(means[:,i],[.025,.975]).tolist())
                      for i,k in enumerate(METHODS[1:])}
    dy=y-np.array([z["d0"] for z in rows])
    err=float(error["pred"].mean())
    denom=float(np.var(dy))
    out.update(delta_r2=(1-err/denom) if denom>0. else None,
               interaction_mean=float((y-pred["pred"]).mean()),
               interaction_rms=float(np.sqrt(err)))
    return out


def main(root):
    seal=json.loads((root/"seal.json").read_text())
    for name in ("predictions","solo","clean"):
        assert seal[name+"_sha"]==sha(root/(name+".jsonl"))
    joint_audit=json.loads((root/"joint_audit.json").read_text())
    assert joint_audit["finished_utc"]>=seal["timestamp_utc"]
    assert all(max(t.values())==0. for t in joint_audit["diagonal"])
    pred={key(x):x for x in load(root/"predictions.jsonl")}
    actual={key(x):x for f in sorted((root/"joint").glob("*.jsonl")) for x in load(f)}
    assert actual.keys()==pred.keys()
    n=len(json.loads((root/"manifest.json").read_text())["items"])
    levels=json.loads((root/"manifest.json").read_text())["nominal_cent_differences"]
    assert len(actual)==n*4*(len(levels)-1)**2
    joined=[dict(pred[k],d=actual[k]["d"],top=actual[k]["top"]) for k in sorted(pred)]
    conflict=[z for z in joined if z["q"]*z["m"]<0]
    agree=[z for z in joined if z["q"]*z["m"]>0]
    boot_seed=2081214
    sections = {"conflict":conflict,"same_direction":agree,
                "conflict_near_boundary":[z for z in conflict if abs(z["pred"])<=.05],
                "conflict_away_boundary":[z for z in conflict if abs(z["pred"])>.05],
                "conflict_same_strength":[z for z in conflict if abs(z["q"])==abs(z["m"])],
                "conflict_unequal_strength":[z for z in conflict if abs(z["q"])!=abs(z["m"])]}
    results={k:measure(v,boot_seed) for k,v in sections.items()}
    m=results["conflict"]
    main_pass=(m["mse_diffs"]["stronger"]["ci"][1]<0 and
               all(m["mse_diffs"][k]["mean"]<0 for k in METHODS[1:]))
    grid=[]
    source_cond={}
    for a in levels:
        for b in levels:
            if not a or not b:
                continue
            cell=[z for z in joined if (z["q"],z["m"])==(a,b)]
            source_cond[a,b]={}
            for z in cell:
                source_cond[a,b].setdefault(z["source"],[]).append(z)
            pa=[];ac=[]
            for tray in source_cond[a,b].values():
                assert len(tray)==4
                pa.append(np.mean([angle(t["pred"],t) for t in tray]))
                ac.append(np.mean([angle(t["d"],t) for t in tray]))
            grid.append(dict(q=a,m=b,S_pred=float(np.mean(pa)),S_actual=float(np.mean(ac)),
                             rank_matches=int(np.sum(np.sign(pa)==np.sign(ac))),n=n))
    with (root/"summary.json").open("x") as f:
        json.dump(dict(main_pass=main_pass,metrics=results,grid=grid,boot=2000,
                       boot_seed=boot_seed,baseline=seal["expected_hw"]),f,indent=2)
        f.write("\n")
    print("gate",main_pass,"baseline",seal["expected_hw"])
    for k,v in results.items():
        print(k,v.get("n"),v.get("methods"),v.get("mse_diffs"))
    print("grid",grid)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
