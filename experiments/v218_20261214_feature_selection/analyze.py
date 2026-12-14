"""Task-by-feature contrasts from paired acoustic donor manipulations."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent


def main():
    files=sorted((ROOT/"results").glob("*.json"))
    assert len(files)==16
    worlds=defaultdict(dict)
    for file in files:
        batch=json.loads(file.read_text())
        assert all(v==0 for v in batch["checks"].values())
        for r in batch["rows"]:
            key=r["source"],r["order"],r["mapping"]
            arm=r["task"],r["arm"],r["donor"]
            assert key not in worlds[arm]
            worlds[arm][key]=r
    keys=sorted(worlds["pitch","clean","X"])
    assert len(keys)==128 and all(set(v)==set(keys) for v in worlds.values())
    sign=np.array([(-1)**(k[1]+k[2]) for k in keys])
    scores={a:np.array([w[k]["logits"][0]-w[k]["logits"][1] for k in keys])*sign for a,w in worlds.items()}
    boot=np.random.default_rng(2181214).integers(32,size=(2000,32))
    def info(x):
        a=x.reshape(32,4).mean(1)
        return dict(mean=float(a.mean()),ci=np.quantile(a[boot].mean(1),[.025,.975]).tolist())
    summary={}
    for task in ("pitch","rate"):
        relevant,irrelevant=("P","R") if task=="pitch" else ("R","P")
        summary[task]=dict(gate=[int((scores[task,"clean",k].reshape(32,4).mean(1)*s>0).sum())
                                  for k,s in (("X",1),("Y",-1))],
                           effects={arm:info(scores[task,arm,irrelevant]-scores[task,arm,relevant])
                                    for arm in ("clean","relay","restore")})
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(tasks=summary, scores={",".join(k):info(v) for k,v in scores.items()}),f,indent=2)
        f.write("\n")
    print(summary)


if __name__=="__main__":
    main()
