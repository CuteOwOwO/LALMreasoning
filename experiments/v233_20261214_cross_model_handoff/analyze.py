"""Paired held-out scores from handoff removal, recovery, or head recovery."""
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np


def analyze(folder):
    files=sorted((folder/"heldout").glob("*.json"))
    assert len(files)==16
    rows=defaultdict(dict)
    for f in files:
        block=json.loads(f.read_text())
        assert all(z==0. for z in block["checks"])
        for r in block["rows"]:
            key=r["source"],r["order"],r["mapping"]
            assert key not in rows[r["arm"]]
            rows[r["arm"]][key]=r
    keys=sorted(rows["X"])
    assert len(keys)==64 and all(set(q)==set(keys) for q in rows.values())
    sign=np.array([(-1)**(key[1]+key[2]) for key in keys])
    score={k:np.array([z[key]["logits"][0]-z[key]["logits"][1] for key in keys])*sign for k,z in rows.items()}
    top={k:np.array([z[key]["top"] for key in keys]) for k,z in rows.items()}
    correct=np.where(sign>0,"A","B")
    other=np.where(sign>0,"B","A")
    both=(top["X"]==correct)&(top["Y"]==other)
    boot=np.random.default_rng(2331214).integers(16,size=(2000,16))
    def stat(z):
        source=z.reshape(16,4).mean(1)
        return dict(mean=float(source.mean()),ci=np.quantile(source[boot].mean(1),[.025,.975]).tolist())
    res=dict(selected=json.loads((folder/"selection.json").read_text()),eligible=int(both.sum()),
             clean=int((top["X"]==correct).sum()),
             scores={k:dict(v=stat(d),flips=int((both&(top[k]==other)).sum())) for k,d in score.items()})
    if "restore" in score:
        res["removed"]=stat(score["remove"]-score["relay"])
        res["restored"]=stat(score["full"]-score["restore"])
        res["restore_fraction"]=float(np.mean(score["full"]-score["restore"])/np.mean(score["full"]-score["relay"]))
    else:
        randoms=np.stack([v for k,v in score.items() if k.startswith("random")])
        res["above_random"]=stat(randoms.mean(0)-score["top4"])
        res["recover_fraction"]=float(np.mean(score["none"]-score["top4"])/np.mean(score["none"]-score["window"]))
        res["recover_fraction_global"]=float(np.mean(score["none"]-score["top4"])/np.mean(score["none"]-score["relay"]))
        if "pitch_top4" in score:
            res["lexical_above_pitch"]=stat(score["pitch_top4"]-score["top4"])
            res["pitch_fraction_global"]=float(np.mean(score["none"]-score["pitch_top4"])/np.mean(score["none"]-score["relay"]))
    return res


if __name__=="__main__":
    root=Path(sys.argv[1])
    if len(sys.argv)>2:
        print(json.dumps(analyze(root/sys.argv[2]),indent=2))
    else:
        result={m.name:analyze(m) for m in sorted(root.iterdir()) if m.is_dir() and (m/"heldout").exists()}
        with (root/"summary.json").open("x") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
        for model,res in result.items():
            print(model,res["eligible"],{k:v["flips"] for k,v in res["scores"].items()},res.get("restore_fraction",res.get("recover_fraction")),res.get("above_random",res.get("restored")))
