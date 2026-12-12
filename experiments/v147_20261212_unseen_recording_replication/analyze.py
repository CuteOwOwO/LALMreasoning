"""Score frozen source-exclusive predictions on the new table and natural rules."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v122_*"))))
from cohort import load

SEED = 1471212
OPS = ("direct", "conditional")


def main():
    raw=(HERE/"predictions.json").read_bytes()
    assert json.loads((HERE/"manifest.json").read_bytes())["predictions"]==sha256(raw).hexdigest()
    predictions=json.loads(raw)
    by_concept=defaultdict(list)
    result=defaultdict(list)
    for b, rows in load(HERE,"omni"):
        for t in b["targets"]:
            by_concept[b["pair"],t["category"]].append(t["id"])
        for j,r in rows:
            k=b["targets"][j["event"]]["id"]
            g=j["gold"]
            event=g//2
            log=r["logits"]
            margin=np.logaddexp(*log[2*event:2*event+2])-np.logaddexp(*log[2*(1-event):2*(1-event)+2])
            correct=r["top"].strip().casefold()==j["labels"][g].casefold()
            result[j["task"],j["mode"],k].append([correct,margin])
    assert len(predictions) == 176
    assert sum(map(len, result.values())) == 2816
    assert set(predictions) == {k for _, _, k in result}
    methods=tuple(next(iter(predictions.values()))["scores"])
    v={"coverage":{},"results":{},"accuracy":{}}
    for op in OPS:
        for mode in ("sound","text"):
            v["accuracy"][op+"/"+mode]=float(np.mean([s[0] for (o,m,c),r in result.items()
                                                      if (o,m)==(op,mode) for s in r]))
        for scope in ("all","matched"):
            items=defaultdict(list)
            for (pair, concept),ids in by_concept.items():
                for a,b in combinations(ids,2):
                    x,y=predictions[a],predictions[b]
                    p,q=np.asarray(x["probabilities"]),np.asarray(y["probabilities"])
                    if scope=="matched" and (min(*p,*q)<.9 or max(abs(p-q))>.03):
                        continue
                    aa,bb=[np.mean(result[op,"sound",c],axis=0) for c in (a,b)]
                    diff=aa-bb
                    out=[]
                    for m in methods:
                        choice=np.sign(x["scores"][m]-y["scores"][m])
                        out.append([choice*diff[0]/2, (1+choice*np.sign(diff[1]))/2])
                    items[pair].append(out)
            cells=np.array([np.mean(xs,axis=0) for xs in items.values()])
            scores=np.concatenate(list(items.values())).mean(axis=0)
            rng=np.random.default_rng(SEED)
            boot=cells[rng.integers(len(cells),size=(10000,len(cells)))].mean(axis=1)
            v["coverage"][op+"/"+scope]=dict(n_pairs=sum(map(len,items.values())),n_event_pairs=len(items))
            v["results"][op+"/"+scope]={m:dict(name_gain=float(scores[i,0]),ordering_accuracy=float(scores[i,1]),
                  name_gain_ci=np.quantile(boot[:,i,0],[.025,.975]).tolist(),
                  incremental_vs_recognition=float((cells[:,i,0]-cells[:,0,0]).mean()),
                  delta_ci=np.quantile(boot[:,i,0]-boot[:,0,0],[.025,.975]).tolist())
                  for i,m in enumerate(methods)}
    (HERE/"results.json").write_text(json.dumps(v,indent=2)+"\n")
    print(v)


if __name__=="__main__":
    main()
