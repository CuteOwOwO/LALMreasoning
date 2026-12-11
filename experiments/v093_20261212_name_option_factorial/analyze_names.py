"""Measure label and display-order dependence, including the original prompt."""
from collections import defaultdict
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v086_*"))))
from analyze import load, grouped, cluster, mean, V85


def main():
    d,blocks,rows=load(93)
    comparisons=0
    identical=0
    for b in blocks:
        base=json.loads((V85/f"block_{b['id']:03}.json").read_text())["results"]
        original={(r["t"],r["order"],r["inv"]):r for r in base if
                  r["kind"]=="assignment" and r["query"]=="sound" and r["rules"]=="text"}
        for r in rows:
            if r["block"]!=b["id"] or r["reverse"] or r["name_set"]!="David/Ben":
                continue
            old=original[r["t"],r["order"],r["inv"]]
            comparisons+=1
            identical+=int(old["logits"]==r["logits"] and old["top"]==r["top"])
    pairs=defaultdict(list)
    for r in rows:
        r["name"]=r["labels"][r["gold"]]
        pairs[r["name_set"],r["pair"],r["reverse"],r["position"]].append(r)
    effects={}
    name_sets=sorted({r["name_set"] for r in rows})
    pair_ids=sorted({r["pair"] for r in rows})
    for names in name_sets:
        effect={}
        for metric in ("acc","margin","global_acc"):
            def m(pair,rev,pos):
                return mean([r[metric] for r in pairs[names,pair,rev,pos]])
            gaps=[{p:m(p,rev,1)-m(p,rev,0) for p in pair_ids} for rev in (0,1)]
            effect[metric]=dict(original=cluster(gaps[0]),reversed=cluster(gaps[1]),
                                averaged=cluster({p:(gaps[0][p]+gaps[1][p])/2 for p in pair_ids}),
                                reverse_minus_original=cluster({p:gaps[1][p]-gaps[0][p] for p in pair_ids}))
        effects[names]=effect
    content=json.dumps(dict(n_predictions=len(rows),original_comparisons=comparisons,
                            original_identical=identical,position_effect=effects,
                            cells=grouped(rows,("name_set","reverse","position"),("acc","margin","global_acc")),
                            by_name=grouped(rows,("name","gold_option","position"),("acc","wrong","margin"))),
                       allow_nan=False,indent=2)+"\n"
    path=d/"summary.json"
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)

if __name__=="__main__":
    main()
