"""Compare sealed predictions to held-out joint acoustic feature forwards."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def key(row):
    return tuple(row[k] for k in ("source","order","mapping","task","q","m"))


def main():
    seal=json.loads((ROOT/"seal.json").read_text())
    audit=json.loads((ROOT/"audit.json").read_text())
    assert audit["time"]>=seal["timestamp"] and len(audit["diagonal"])==96 and max(audit["diagonal"])==0.
    for kind, name in (("pred","predictions.jsonl"),("solo","solo.jsonl")):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==seal[kind+"_sha"]
    preds={key(x):x for x in map(json.loads,(ROOT/"predictions.jsonl").read_text().splitlines())}
    obs={key(x):x for f in (ROOT/"joint").glob("*.jsonl") for x in map(json.loads,f.read_text().splitlines())}
    assert len(obs)==2304 and obs.keys()==preds.keys()
    rows=[(k, preds[k], obs[k]) for k in sorted(obs)]
    result={}
    rng=np.random.default_rng(2191214)
    bootstrap=rng.integers(32,size=(2000,32))
    for task in ("pitch","rate"):
        for label in ("all","feature_conflict"):
            use=[(k,p,o) for k,p,o in rows if k[3]==task and (label=="all" or set(k[-2:])=={"P","R"})]
            raw=np.array([o["logits"][0]-o["logits"][1] for _,_,o in use])
            pred=np.array([p["pred"] for _,p,_ in use])
            best=np.array([p["strongest"] for _,p,_ in use])
            tops=np.array([o["top"] for _,_,o in use])
            def report(x):
                return dict(rmse=float(np.sqrt(np.mean((x-raw)**2))),matches=int((tops==np.where(x>0,32,np.where(x<0,33,-1))).sum()))
            delta=((raw-pred)**2-(raw-best)**2).reshape(32,-1).mean(1)
            result[task+"_"+label]=dict(n=len(raw),add=report(pred),stronger=report(best),
                mse_delta=float(delta.mean()),ci=np.quantile(delta[bootstrap].mean(1),[.025,.975]).tolist())
    with (ROOT/"summary.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result)


if __name__=="__main__":
    main()
