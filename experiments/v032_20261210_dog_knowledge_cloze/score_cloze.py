import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
V31 = next(HERE.parent.glob("v031_*"))
MODES = ("sound", "text", "tts")
SEED = 20261210


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records():
    hashes=json.loads((HERE/"complete.json").read_text())["records"]
    assert len(hashes)==109
    data={}
    for name,digest in hashes.items():
        p=HERE/"records"/name
        assert sha(p)==digest
        row=json.loads(p.read_text())
        data[row["id"]]=row["answers"]
    return data


def score(data, subject, split):
    def odds(k):
        values=[data[k][f"{split}_{i}"]["logits"] for i in range(8)]
        return np.array([dog-cow for dog,cow in values])
    raw=odds(subject)
    centered=raw-odds("control_blank")
    hit=lambda x: (x>0).astype(float)+.5*(x==0)
    return expit(centered),hit(centered),hit(raw)


def interval(delta):
    rng=np.random.default_rng(SEED)
    pair=rng.integers(len(delta),size=(10000,len(delta)))
    item=rng.integers(8,size=(10000,8))
    joint=delta[pair[:,:,None],item[:,None,:]].mean(axis=(1,2))
    return dict(joint=np.quantile(joint,[.025,.975]).tolist(),
                fixed_items=np.quantile(delta[pair].mean(axis=(1,2)),[.025,.975]).tolist())


def compare(edges, data):
    rows=[]
    for dist,a,b in edges:
        da,db=[score(data,k,"dev")[0].mean() for k in (a,b)]
        if da==db:
            continue
        high,low=(a,b) if da>db else (b,a)
        row=dict(high=high,low=low,confidence_distance=dist,dev_gap=abs(da-db))
        for label,k in [("high",high),("low",low)]:
            prob,cal,raw=score(data,k,"test")
            row[label+"_cal"]=cal.tolist()
            row[label+"_raw"]=raw.tolist()
            row[label+"_prob"]=prob.tolist()
        rows.append(row)
    out=dict(n=len(rows),total_edges=len(edges),rows=rows)
    if not rows:
        return out
    out["prefer"]=Counter(r["high"].rsplit("_",1)[1] for r in rows)
    out["dev_gap"]=float(np.mean([r["dev_gap"] for r in rows]))
    for key in ("cal","raw","prob"):
        hi,lo=[np.array([r[s+"_"+key] for r in rows]) for s in ("high","low")]
        fixed={}
        for mode in MODES:
            eligible=[r for r in rows if mode in [r[t].rsplit("_",1)[1] for t in ("high","low")]]
            if eligible and all(r["high"].rsplit("_",1)[1]!=r["low"].rsplit("_",1)[1] for r in eligible):
                baseline=[r[("high_" if r["high"].endswith("_"+mode) else "low_")+key] for r in eligible]
                fixed[mode]=dict(n=len(eligible),fixed=float(np.mean(baseline)),selected=float(np.mean([r["high_"+key] for r in eligible])))
        out[key]=dict(high=float(hi.mean()),low=float(lo.mean()),difference=float((hi-lo).mean()),
                      interval=interval(hi-lo),fixed_mode=fixed,per_item_gap=(hi-lo).mean(axis=0).tolist())
    return out


def main():
    data=records()
    controls={}
    for k in sorted(k for k in data if k.startswith(("control_","cow_"))):
        by_split={}
        for split in ("dev","test"):
            _,cal,raw=score(data,k,split)
            if "cow" in k:
                cal,raw=1-cal,1-raw
            by_split[split]=dict(cal=float(cal.mean()),raw=float(raw.mean()),items_cal=cal.tolist())
        controls[k]=by_split
    gate=all(controls[f"control_{animal}{i}"][split]["cal"]>=.75 for animal in ("dog","cow") for i in (0,1) for split in ("dev","test"))
    edges=json.loads((V31/"matching.json").read_text())
    out=dict(controls=controls,gate=gate,primary=compare(edges["primary"],data),
             within={m:compare(e,data) for m,e in edges["within"].items()},
             hashes={p.name:sha(p) for p in (V31/"matching.json",HERE/"complete.json",Path(__file__))},numpy=np.__version__)
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print("gate",gate, {k:{s:(v["cal"],v["raw"]) for s,v in val.items()} for k,val in controls.items()})
    for k,v in [("primary",out["primary"]),*out["within"].items()]:
        print(k,v["n"],[(t,v[t]["high"],v[t]["low"],v[t]["interval"]["joint"]) for t in ("cal","raw","prob")])

if __name__=="__main__":
    main()
