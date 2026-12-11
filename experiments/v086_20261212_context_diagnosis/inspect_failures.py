"""Recover complete original questions and diagnostics for decisive failures."""
from pathlib import Path
import json
from collections import defaultdict, Counter

from analyze import HERE, V85, load, score


def main():
    _,blocks,rows=load(86)
    report=json.loads((HERE/"summary.json").read_text())
    grouped=defaultdict(list)
    for row in rows:
        k=tuple(row[x] for x in ("block","t","order","inv","rules","query"))
        grouped[k].append(row)
    cases=[]
    for ep in report["episodes"]:
        if not (ep["rules"]=="text" and ep["query"]=="sound" and ep["assigns_wrong"] and
                ep["recognizes"] and ep["finds_row"] and ep["reads_both_names"]):
            continue
        k=tuple(ep[x] for x in ("block","t","order","inv","rules","query"))
        b,t,order,inv,r,q=k
        ds=grouped[k]
        candidates=json.loads((V85/f"block_{b:03}.json").read_text())["results"]
        chosen={}
        for pos in (order,1-order):
            matches=[j for j in candidates if j["kind"]=="assignment" and
                     (j["t"],j["order"],j["inv"],j["rules"],j["query"])==(t,pos,inv,r,q)]
            assert len(matches)==1
            j=matches[0]
            chosen["original" if pos==order else "swapped"]=j
        cases.append(dict(target=blocks[b]["targets"][t]["id"],category=blocks[b]["targets"][t]["category"],
                          prefix=ds[0]["prefix"],waves=ds[0]["waves"],
                          assignment=chosen["original"],assignment_swapped=chosen["swapped"],
                          margin_after_swap=score(chosen["swapped"],chosen["swapped"])["margin"],
                          diagnostics=[{k:j[k] for k in ("kind","question","labels","gold","logits","probs","top")}
                                       for j in ds], **ep))
    cases.sort(key=lambda r:(-min(-r["assignment_margin"],r["margin_after_swap"]),r["block"]))
    result=dict(cases=cases,cases_by_position=Counter(x["position"] for x in cases),
                unique_targets=len(set(r["target"] for r in cases)))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
