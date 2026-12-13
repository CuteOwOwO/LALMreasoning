"""Estimate matched-query span effects on the independent v196 speakers."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=next(ROOT.parent.glob("v196_*"))
ANALYZE=next(ROOT.parent.glob("v188_*/analyze.py"))
spec=importlib.util.spec_from_file_location("v188_span_holdout_analysis",ANALYZE)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def main():
    cohort=p.read(OLD/"sources.json")
    keys=[(s,o,m) for s in cohort["ids"] for o,m in p.PERMUTATIONS]
    ref=p.indexed([r for f in sorted((OLD/"results").glob("*.json")) for r in p.read(f)["rows"]],
                  lambda r:(r["source"],r["order"],r["mapping"],r["arm"]))
    eligible=[ref[(*k,"clean_X")]["top"]==(32,33)[k[1]^k[2]]
              and ref[(*k,"clean_Y")]["top"]==(32,33)[1^k[1]^k[2]] for k in keys]
    assert len(keys)==128 and sum(eligible)==54
    rows=[]
    groups={}
    for b in range(16):
        data=p.read(ROOT/"results"/f"{b:03}.json")
        assert max(data["checks"].values())==0.
        assert not groups or groups==data["indices"]
        groups=data["indices"]
        rows.extend(data["rows"])
    idx=p.indexed(rows,lambda r:(r["source"],r["order"],r["mapping"],r["donor"],r["arm"]))
    assert len(idx)==128*2*len(groups)
    boots=np.random.default_rng(2061214).integers(0,32,(2000,32))
    results, arrays={},{}
    for c in "YC":
        for a in groups:
            trial=[idx[(*k,c,a)] for k in keys]
            s=p.margins(trial)
            arrays[c,a]=s
            flips=sum(v and t["top"]==ref[(*k,"clean_Y")]["top"]
                      for k,t,v in zip(keys,trial,eligible,strict=True))
            results[c+"_"+a]=dict(score=p.info(s,boots),flips=int(flips),eligible=sum(eligible))
    paired={a:p.info(arrays["Y","question_mapping"]-arrays["Y",a],boots)
            for a in ("question_instruction","mapping_instruction_connector")}
    sufficient=(results["Y_question_mapping"]["score"]["ci"][1]<0
                and results["C_question_mapping"]["score"]["ci"][0]>0)
    matched=all(v["ci"][1]<0 for v in paired.values())
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(row_count=len(rows),groups=groups,results=results,paired=paired,
                       sufficient=sufficient,matched=matched),f,indent=2)
        f.write("\n")
    for arm,d in results.items():
        print(arm,round(d["score"]["mean"],5),d["score"]["ci"],d["flips"],d["eligible"])
    print("sufficient",sufficient,"matched",matched,"paired",paired)


if __name__=="__main__":
    main()
