import hashlib,json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
V6=next(HERE.parent.glob("v006_*"))
V7=next(HERE.parent.glob("v007_*"))
V12=next(HERE.parent.glob("v012_*"))
MODES=("sound","text","tts")

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def write(p,v):p.write_text(json.dumps(v,indent=2)+"\n")

def main():
    assert not (HERE/"selected.json").exists()
    manifest=rows(V6/"manifest.jsonl")
    ix={r["sample_id"]:r for r in rows(V6/"features_index.jsonl")}
    x={}
    for k,r in ix.items():
        assert sha(r["feature_path"])==r["feature_sha256"]
        x[k]=np.load(r["feature_path"],mmap_mode="r")[31,0].astype(float)
    dists={}
    for c in sorted({r["concept"] for r in manifest}):
        cc=[r for r in manifest if r["concept"]==c]
        t=[x[r["sample_id"]] for r in cc if r["split"]=="train" and r["modality"]=="text"]
        assert len(t)==24
        center=np.mean(t,axis=0)
        scale=np.median(np.linalg.norm(t-center,axis=1))
        for m in MODES:
            group=[r for r in cc if r["modality"]==m]
            dist=np.array([np.linalg.norm(x[r["sample_id"]]-center)/scale for r in group])
            train=dist[[r["split"]=="train" for r in group]]
            assert len(train)==24 and train.std()>0
            for r,d in zip(group,dist):
                dists[r["sample_id"]]=dict(scaled=d,z=(d-train.mean())/train.std())
    cutoff=np.quantile([dists[r["sample_id"]]["scaled"] for r in manifest if r["split"]=="validation" and r["modality"]=="text"],.95,method="higher")
    test=sorted({r["pair_id"] for r in manifest if r["split"]=="test"})
    sel={}
    for k in test:
        ds={m:dists[k+"_"+m] for m in MODES}
        sel[k]=dict(dist=ds,inside={m:bool(ds[m]["scaled"]<=cutoff) for m in MODES},
                    relative=min(("sound","tts"),key=lambda m:ds[m]["z"]), raw=min(("sound","tts"),key=lambda m:ds[m]["scaled"]))
    write(HERE/"selected.json",dict(cutoff=cutoff,table=sel))
    qa=defaultdict(dict)
    for r in rows(V12/"predictions.jsonl"):
        qa[r["sample_id"]][r["variant"]]=int(r["correct"])
    rec={r["sample_id"]:r["recognition"]["correct"] for r in rows(V7/"predictions.jsonl")}
    outcomes=[]
    for k,s in sel.items():
        ns={}
        for m in MODES+("question_only",):
            vals=qa[k+"_"+m]
            assert len(vals)==4
            ns[m]=sum(vals.values())
        outcomes.append(dict(pair=k,c=k.rsplit("_",1)[0],all_recognized=all(rec[k+"_"+m] for m in MODES),hits=ns,**s))
    write(HERE/"pairs.json",outcomes)
    report={}
    for scope,rr in (("all",outcomes),("recognized",[r for r in outcomes if r["all_recognized"]])):
        s=dict(n=len(rr),inside={},hits={},four_right_outside={},four_right_outside_blank_zero={},text_comparison={},choice={})
        for m in MODES+("question_only",):
            s["hits"][m]=sum(r["hits"][m] for r in rr)
            if m=="question_only":continue
            s["inside"][m]=sum(r["inside"][m] for r in rr)
            perfect=[r for r in rr if not r["inside"][m] and r["hits"][m]==4]
            s["four_right_outside"][m]=len(perfect)
            s["four_right_outside_blank_zero"][m]=[r["pair"] for r in perfect if r["hits"]["question_only"]==0]
            if m!="text":
                v=[r["hits"][m]-r["hits"]["text"] for r in rr]
                s["text_comparison"][m]=dict(win=sum(d>0 for d in v),tie=v.count(0),loss=sum(d<0 for d in v),win_by_four=[r["pair"] for r,d in zip(rr,v) if d==4],loss_by_four=[r["pair"] for r,d in zip(rr,v) if d==-4])
        for rule in ("relative","raw"):
            g=defaultdict(list)
            vals=[]
            for r in rr:
                k=r[rule];h=r["hits"]
                near=h[k]; far=h["tts" if k=="sound" else "sound"]
                vals.append((near,far))
                g[r["c"]].append((near-far)/8)
            groups=[np.array(a) for a in g.values()]
            draw=np.random.default_rng(20261210).integers(0,len(groups),(10000,len(groups)))
            bootstrap=np.array([a.sum() for a in groups])[draw].sum(1)/np.array([len(a) for a in groups])[draw].sum(1)
            close,far=np.sum(vals,axis=0).tolist()
            s["choice"][rule]=dict(selected=dict(Counter(r[rule] for r in rr)),near_hits=close,far_hits=far,
                gain_vs_random_pp=(close-far)*100/(8*len(rr)),interval_pp=(100*np.quantile(bootstrap,[.025,.975])).tolist())
        report[scope]=s
    write(HERE/"summary.json",dict(scopes=report,seed=20261210,numpy=np.__version__,model=json.loads((V6/"config.json").read_text())["model"],
        hashes={str(p):sha(p) for p in [V6/"features_index.jsonl",V6/"manifest.jsonl",V7/"predictions.jsonl",V12/"predictions.jsonl",HERE/"selected.json",HERE/"analyze.py",HERE/"protocol.md"]}))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
