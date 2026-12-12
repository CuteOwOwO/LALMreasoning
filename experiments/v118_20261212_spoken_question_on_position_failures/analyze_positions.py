"""Compare the known position-sensitive task with its spoken wording."""
import json
from pathlib import Path
import sys
from collections import defaultdict

HERE=Path(__file__).resolve().parent
V96=next(HERE.parent.glob("v096_*"))
sys.path.insert(0,str(V96))
from analyze_campaign import load, grouped, cluster, mean, write, METRICS


def main():
    d,_,spoken=load(118)
    _,_,original=load(93)
    fields=("block","t","order","inv","reverse","name_set")
    baseline={tuple(r[k] for k in fields):r for r in original}
    keys=defaultdict(dict)
    for r in spoken:
        k=tuple(r[f] for f in fields)
        a=baseline[k]
        assert r["gold"]==a["gold"] and r["labels"]==a["labels"]
        assert r["waves"][0]==a["waves"][0] and r["position"]==a["position"]
        keys[k][r["question_route"]]=r
    assert keys.keys()==baseline.keys() and all(len(x)==3 for x in keys.values())
    pre=defaultdict(list)
    comparisons=defaultdict(list)
    salvage=defaultdict(list)
    for k,arms in keys.items():
        orig=baseline[k]
        a=arms["text"]
        for mode,b in dict(arms,original=orig).items():
            pre[orig["name_set"],orig["reverse"],orig["position"],mode].append(b)
            comparisons[mode,orig["pair"],orig["position"]].append(b)
            if not a["strict"] and mode in ("slt","awb"):
                salvage[mode,orig["position"]].append(b["strict"])
    effects={}
    pairs=sorted({x["pair"] for x in original})
    for mode in ("text","slt","awb","original"):
        effects[mode]={}
        for metric in METRICS:
            def avg(q,p,pos):
                return mean([x[metric] for x in comparisons[q,p,pos]])
            effects[mode][metric]=dict(first=cluster({p:avg(mode,p,0) for p in pairs}),
                second=cluster({p:avg(mode,p,1) for p in pairs}),
                position_effect=cluster({p:avg(mode,p,1)-avg(mode,p,0) for p in pairs}),
                first_vs_marked_text=cluster({p:avg(mode,p,0)-avg("text",p,0) for p in pairs}))
    cells={"/".join(map(str,k)):dict(n=len(v),**{m:mean([r[m] for r in v]) for m in METRICS}) for k,v in pre.items()}
    write(d/"summary.json",dict(n_predictions=len(spoken),cells=cells,effects=effects,
          baseline_failure_salvage={str(k):dict(n=len(v),rate=mean(v)) for k,v in salvage.items()}))

if __name__=="__main__":
    main()
