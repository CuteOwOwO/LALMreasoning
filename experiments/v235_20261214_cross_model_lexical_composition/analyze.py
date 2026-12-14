"""Score prospective grouped audio evidence prediction and perturbation size."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent


def key(x):
    return tuple(x[k] for k in ("source","order","mapping","q","m"))


def analyze(folder):
    s=json.loads((folder/"seal.json").read_text())
    assert json.loads((folder/"finished.json").read_text())["time"]>=s["time"]
    for name,short in (("predictions","pred"),("solo","solo")):
        assert hashlib.sha256((folder/(name+".jsonl")).read_bytes()).hexdigest()==s[short]
    joined={key(x):x for f in (folder/"joint").glob("*.jsonl") for x in map(json.loads,f.read_text().splitlines())}
    pred={key(x):x for x in map(json.loads,(folder/"predictions.jsonl").read_text().splitlines())}
    assert len(pred)==256 and pred.keys()==joined.keys()
    boot=np.random.default_rng(2351214).integers(16,size=(2000,16))
    result={}
    for label in ("conflict","aligned"):
        keys=[k for k in sorted(joined) if (k[-2]!=k[-1])==(label=="conflict")]
        y=np.array([joined[k]["logits"][0]-joined[k]["logits"][1] for k in keys])
        tops=np.array([joined[k]["top"] for k in keys])
        values={h:np.array([pred[k][h] for k in keys]) for h in ("pred","stronger","d0","q_only","m_only")}
        errors={h:(v-y)**2 for h,v in values.items()}
        d=(errors["pred"]-errors["stronger"]).reshape(16,-1).mean(1)
        result[label]=dict(n=len(y),delta_mse=float(d.mean()),
            delta_ci=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
            metrics={h:dict(rmse=float(np.sqrt(e.mean())),
                     same=int((tops==np.where(values[h]>0,"A",np.where(values[h]<0,"B",""))).sum()))
                     for h,e in errors.items()},non_ab=int((~np.isin(tops,("A","B"))).sum()))
    solo=list(map(json.loads,(folder/"solo.jsonl").read_text().splitlines()))
    anchors={k[:3]:r["logits"][0]-r["logits"][1] for r in solo if (k:=key(r))[-2:]==("Z","Z")}
    result["branch_effect_rms"]={}
    for group in ("q","m"):
        deltas=[r["logits"][0]-r["logits"][1]-anchors[key(r)[:3]] for r in solo if r[group]!="Z"]
        result["branch_effect_rms"][group]=float(np.sqrt(np.mean(np.square(deltas))))
    if (folder/"clean.jsonl").exists():
        clean=list(map(json.loads,(folder/"clean.jsonl").read_text().splitlines()))
        result["native"]={}
        for world,sign in (("X",1),("Y",-1)):
            subset=[r for r in clean if r["world"]==world]
            correct=[(r["top"]==("A" if sign*(-1)**(r["order"]+r["mapping"])>0 else "B")) for r in subset]
            result["native"][world]=dict(top_correct=int(sum(correct)),n=len(subset))
    norm=list(map(json.loads,(folder/"norms.jsonl").read_text().splitlines()))
    result["relative_state_rms"]={}
    for group in ("q","m"):
        subset=[r for r in norm if r[group]!="Z"]
        result["relative_state_rms"][group]=float(np.sqrt(np.mean([r["patched"]**2 for r in subset])/
                                                               np.mean([r["clean_delta"]**2 for r in subset])))
    return result


if __name__=="__main__":
    if len(sys.argv)>1:
        print(json.dumps(analyze(ROOT/sys.argv[1]),indent=2))
    else:
        outputs={m.name:analyze(m) for m in sorted(ROOT.iterdir()) if m.is_dir() and (m/"finished.json").exists()}
        with (ROOT/"summary.json").open("x") as f:
            json.dump(outputs,f,indent=2)
            f.write("\n")
        print(json.dumps(outputs,indent=2))
