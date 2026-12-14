"""Quantify recovery from distinct text regions during the selected handoff."""
from pathlib import Path
import json

import numpy as np

ROOT=Path(__file__).resolve().parent


def read(folder):
    files=sorted((folder/"heldout").glob("*.json"))
    assert len(files)==16
    data={}
    for file in files:
        batch=json.loads(file.read_text())
        assert all(i==0 for i in batch["checks"])
        for row in batch["rows"]:
            k=row["source"],row["order"],row["mapping"]
            assert k not in data.setdefault(row["arm"],{})
            data[row["arm"]][k]=row
    keys=sorted(data["X"])
    assert len(keys)==64 and all(set(x)==set(keys) for x in data.values())
    orient=np.array([(-1)**(o+m) for _,o,m in keys])
    values={a:np.array([rows[k]["logits"][0]-rows[k]["logits"][1] for k in keys])*orient for a,rows in data.items()}
    tops={a:np.array([rows[k]["top"] for k in keys]) for a,rows in data.items()}
    good=(tops["X"]==np.where(orient>0,"A","B"))&(tops["Y"]==np.where(orient>0,"B","A"))
    draws=np.random.default_rng(2371214).integers(16,size=(2000,16))
    def stat(x):
        s=x.reshape(16,4).mean(1)
        return dict(mean=float(s.mean()),ci=np.quantile(s[draws].mean(1),[.025,.975]).tolist())
    labels=("Q","M","QM","Other","Window")
    normal=np.mean(values["none"]-values["restore_Window"])
    return dict(eligible=int(good.sum()),
                flips={k:int((good&(v==tops["Y"])).sum()) for k,v in tops.items()},
                effects={k:dict(restore=stat(values["none"]-values["restore_"+k]),
                                fraction=float(np.mean(values["none"]-values["restore_"+k])/normal),
                                remove=stat(values["remove_"+k]-values["relay"])) for k in labels})


if __name__=="__main__":
    out={d.name:read(d) for d in sorted(ROOT.iterdir()) if d.is_dir() and (d/"heldout").exists()}
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2)
        f.write("\n")
    print(json.dumps(out,indent=2))
