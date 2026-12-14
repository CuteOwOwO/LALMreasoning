"""Quantify answer changes and orientation-balanced scores on held-out pairs."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def model_summary(folder):
    rows=defaultdict(dict)
    selection=json.loads((folder/"selection.json").read_text())
    batches=sorted((folder/"heldout").glob("*.json"))
    assert len(batches)==16
    native=[]
    for file in batches:
        batch=json.loads(file.read_text())
        assert all(max(v.values())==0. for v in batch["checks"])
        native.extend(batch["native"])
        for r in batch["rows"]:
            key=r["source"],r["order"],r["mapping"]
            assert r["start"]==(-1 if r["arm"] in ("X","Y") else selection["window"][0])
            assert key not in rows[r["arm"]]
            rows[r["arm"]][key]=r
    keys=sorted(rows["X"])
    assert len(keys)==64 and all(set(v)==set(keys) for v in rows.values())
    sign=np.array([(-1)**(o+m) for _,o,m in keys])
    score={k:np.array([v[id_]["logits"][0]-v[id_]["logits"][1] for id_ in keys])*sign
          for k,v in rows.items()}
    top={k:np.array([v[id_]["top"] for id_ in keys]) for k,v in rows.items()}
    x_expected=np.where(sign>0,"A","B")
    y_expected=np.where(sign>0,"B","A")
    good=(top["X"]==x_expected)&(top["Y"]==y_expected)
    base=score["X"].reshape(16,4).mean(1)
    donor=score["Y"].reshape(16,4).mean(1)
    boot=np.random.default_rng(2271214).integers(16,size=(2000,16))
    def info(arr):
        a=arr.reshape(16,4).mean(1)
        return dict(mean=float(a.mean()),ci=np.quantile(a[boot].mean(1),[.025,.975]).tolist())
    summary=dict(window=selection["window"],native=native,
        gate=dict(x=int((base>0).sum()),y=int((donor<0).sum())),eligibility=int(good.sum()),
        clean_top=dict(x=int((top["X"]==x_expected).sum()),y=int((top["Y"]==y_expected).sum())),
        conditions={},contrast=info(score["answer"]-score["after_audio"]))
    for k,v in score.items():
        summary["conditions"][k]=dict(margin=info(v),shift=info(score["X"]-v),
            flips=int((good&(top[k]==y_expected)).sum()), top_y=int((top[k]==y_expected).sum()),
            sources_y=int((v.reshape(16,4).mean(1)<0).sum()))
    return summary


def main(root):
    result={m.name:model_summary(m) for m in sorted(root.iterdir()) if m.is_dir() and (m/"heldout").exists()}
    with (root/"summary.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
