"""Can input-side signals select between sound and its self-generated description?"""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v122_*"))))
from cohort import V121,load,recognition

V081=next(HERE.parent.glob("v081_*"))
sys.path.insert(0,str(V081))
from common import CONCEPTS

SEED=1481212
ARMS=("sound","self_only","self_plus_sound")


def read():
    expressions={k:re.compile(r"\b(?:"+r+r")\b",re.I) for k,_,r in CONCEPTS}
    acoustic=json.loads((V081/"acoustic_style_features.json").read_bytes())
    old={b["id"]:rows for b,rows in load(V121)}
    for block,items in load(next(HERE.parent.glob("v130_*")),"audio"):
        records=defaultdict(list)
        for j,r in items:
            if j["task"]=="direct" and j["arm"] in ARMS:
                e=j["event"]
                g=j["gold"]
                records[e,j["arm"]].append((r["top"].strip().casefold()==j["labels"][g].casefold(),
                                            j["description"]))
        for event in range(2):
            if (event,"sound") not in records:
                continue
            target, other=block["targets"][event],block["targets"][1-event]
            y=np.array([np.mean([ok for ok,d in records[event,arm]]) for arm in ARMS])
            rec=recognition(old[block["id"]],event)
            mean_rec=np.mean([rec["sound",r] for r in (0,1)])
            caption=records[event,"sound"][0][1]
            same,opposite=[bool(expressions[t["category"]].search(caption)) for t in (target,other)]
            singleton=same!=opposite
            agreement=singleton and (same==(mean_rec>0))
            shapes=acoustic[target["id"]+"_sound"][1:5]
            yield block["pair"], [abs(mean_rec),len(caption.split()),singleton,agreement,*shapes], y


def main():
    pairs,x,y=map(np.asarray,zip(*read()))
    scores=np.empty_like(y)
    for p in np.unique(pairs):
        h=pairs==p
        train=x[~h]
        mu,sigma=train.mean(axis=0),np.maximum(train.std(axis=0),1e-12)
        z=(x-mu)/sigma
        prior=y[~h].mean(axis=0)
        w=np.linalg.solve(z[~h].T@z[~h]+len(train)*np.eye(x.shape[1]),z[~h].T@(y[~h]-prior))
        scores[h]=z[h]@w+prior
    candidates={"always_sound":np.zeros(len(y),dtype=int),"always_caption":np.ones(len(y),dtype=int),
                "always_both":np.full(len(y),2,dtype=int),"learned":scores.argmax(axis=1),
                "caption_if_agree":x[:,3].astype(int),"oracle":y.argmax(axis=1)}
    report={}
    for label,scheme in candidates.items():
        observed=y[np.arange(len(y)),scheme]
        delta=observed-y[:,1]
        by_pair=[np.mean(delta[pairs==p]) for p in np.unique(pairs)]
        rng=np.random.default_rng(SEED)
        ci=np.quantile(rng.choice(by_pair,size=(10000,len(by_pair))).mean(axis=1),[.025,.975])
        report[label]=dict(accuracy=float(observed.mean()),delta_vs_caption=float(delta.mean()),
                           cluster_ci=ci.tolist(),choices=dict(zip(ARMS,np.bincount(scheme,minlength=3).tolist())))
    (HERE/"results.json").write_text(json.dumps(dict(n=len(y),schemes=report),indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
