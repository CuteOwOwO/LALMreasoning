"""Rank heads on development data and test their matched comparisons."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np


def main(root, split):
    files=sorted((root/"results").glob("*.json"))
    assert len(files)==16
    grouped=defaultdict(dict)
    for file in files:
        b=json.loads(file.read_text())
        assert all(v==0 for v in b["checks"].values())
        for r in b["rows"]:
            key=r["source"],r["order"],r["mapping"]
            assert key not in grouped[r["donor"]]
            grouped[r["donor"]][key]=r
    keys=sorted(grouped["X"])
    assert len(keys)==128 and len({k[0] for k in keys})==32
    assert all(set(v)==set(keys) for v in grouped.values())
    orient=np.array([(-1)**(k[1]+k[2]) for k in keys])
    score={k:np.array([v[r]["logits"][0]-v[r]["logits"][1] for r in keys])*orient for k,v in grouped.items()}
    top={k:np.array([v[r]["top"] for r in keys]) for k,v in grouped.items()}
    ids = json.loads((root/"runtime.json").read_text()).get("answer_ids", [32,33])
    eligible=(top["X"]==np.where(orient>0,*ids))&(top["Y"]==np.where(orient>0,*ids[::-1]))
    boot=np.random.default_rng(2161214).integers(32,size=(2000,32))
    def info(x):
        s=x.reshape(32,4).mean(1)
        return dict(mean=float(s.mean()),ci=np.quantile(s[boot].mean(1),[.025,.975]).tolist())
    out=dict(scores={k:info(v) for k,v in score.items()}, eligible=int(eligible.sum()),
             flips={k:int((eligible&(v==top["Y"])).sum()) for k,v in top.items()}, effects={})
    for k in sorted(a[8:] for a in score if a.startswith("restore_")):
        restore=score["none"]-score["restore_"+k]
        remove=score["remove_"+k]-score["relay"]
        out["effects"][k]=dict(remove=info(remove),restore=info(restore),average=float((restore+remove).mean()/2))
    if split=="dev":
        ordered=sorted(out["effects"],key=lambda k:(-out["effects"][k]["average"],k))
        out["ranked"]=[list(map(int,k.split("-"))) for k in ordered]
        print("first",out["ranked"][:8],[round(out["effects"][k]["average"],5) for k in ordered[:8]])
    else:
        out["matched_deltas"]={}
        for n in (2,4):
            if f"restore_top{n}" not in score:
                continue
            out["matched_deltas"][n]=dict(
                restore=info(score[f"restore_matched{n}"]-score[f"restore_top{n}"]),
                remove=info(score[f"remove_top{n}"]-score[f"remove_matched{n}"]))
        print(out["effects"],out["matched_deltas"],out["flips"],out["eligible"])
    with (root/"summary.json").open("x") as f:
        json.dump(out,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
