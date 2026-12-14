"""Quantify feature selection by the selected and random matched heads."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def main():
    grouped=defaultdict(dict)
    files=sorted((ROOT/"results").glob("*.json"))
    assert len(files)==16
    parent=next(ROOT.parent.glob("v218_*"))
    for f in files:
        rows=json.loads(f.read_text())
        old=json.loads((parent/"results"/f.name).read_text())
        old_relay={(r["source"],r["order"],r["mapping"],r["task"],r["donor"]):r
                   for r in old["rows"] if r["arm"]=="relay"}
        assert all(k==0 for k in rows["checks"].values())
        for r in rows["rows"]:
            key=r["source"],r["order"],r["mapping"]
            bucket=r["task"],r["arm"],r["donor"]
            assert key not in grouped[bucket]
            if r["arm"]=="relay":
                expected=old_relay[(*key,r["task"],r["donor"])]
                assert expected["logits"]==r["logits"] and expected["top"]==r["top"]
            grouped[bucket][key]=r
    keys=sorted(next(iter(grouped.values())))
    assert len(keys)==128 and all(set(v)==set(keys) for v in grouped.values())
    direction=np.array([(-1)**(k[1]+k[2]) for k in keys])
    measures={k:np.array([v[m]["logits"][0]-v[m]["logits"][1] for m in keys])*direction for k,v in grouped.items()}
    boot=np.random.default_rng(2221214).integers(32,size=(2000,32))
    def info(x):
        s=x.reshape(32,4).mean(1)
        return dict(mean=float(s.mean()),ci=np.quantile(s[boot].mean(1),[.025,.975]).tolist())
    result={}
    for task in ("pitch","rate"):
        P,R=("P","R") if task=="pitch" else ("R","P")
        contrasts={arm:measures[task,arm,R]-measures[task,arm,P] for t,arm,w in measures if t==task and w==P}
        randoms=np.stack([v for k,v in contrasts.items() if k.startswith("random")])
        result[task]=dict(selectivity={k:info(v) for k,v in contrasts.items()},
                          above_random_mean=info(contrasts["restore_top4"]-randoms.mean(0)))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result)


if __name__=="__main__":
    main()
