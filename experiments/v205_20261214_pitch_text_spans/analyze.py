"""Summarize donor transfer under literal-span routing restrictions."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v188_*"))
spec = importlib.util.spec_from_file_location("v188_spans_analysis", PARENT/"analyze.py")
p = importlib.util.module_from_spec(spec)
SPANS=("connector","question","mapping","instruction")
spec.loader.exec_module(p)


def main():
    clean_scores,keys,L,clean,boot,_ = p.clean_only()
    ref = {(r["source"],r["order"],r["mapping"]):r for r in clean.values() if r["donor"]=="Y"}
    eligible = [clean[(*k,"X",L)]["top"] == (32,33)[k[1]^k[2]]
                and ref[k]["top"] == (32,33)[1^k[1]^k[2]] for k in keys]
    rows = []
    sample = None
    for i in range(32):
        b = p.read(ROOT/"results"/f"{i:03}.json")
        assert max(b["checks"].values())==0.
        if sample is None:
            sample = {k:b[k] for k in ("indices","tokens")}
        assert b["indices"]==sample["indices"]
        rows.extend(b["rows"])
    idx=p.indexed(rows,lambda q:(q["source"],q["order"],q["mapping"],q["donor"],q["arm"]))
    assert len(idx)==4608
    arms = ["all",*[f"only_{g}" for g in SPANS],*[f"except_{g}" for g in SPANS]]
    results={}
    for c in ("Y","C"):
        selects = {a:[idx[(*k,c,a)] for k in keys] for a in arms}
        raw = {a:p.margins(s) for a,s in selects.items()}
        for a,x in raw.items():
            flips=sum(ok and q["top"]==ref[k]["top"] for k,q,ok in zip(keys,selects[a],eligible,strict=True))
            results[f"{c}_{a}"]=dict(score=p.info(x,boot),diff_from_all=p.info(x-raw["all"],boot),
                                    flips=flips,eligible=sum(eligible))
    result=dict(row_count=len(idx),roles=sample,clean_X=p.info(clean_scores["X"],boot),results=results)
    with (ROOT/"summary.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(sample)
    for a,out in results.items():
        print(a,round(out["score"]["mean"],5),out["score"]["ci"],out["flips"],out["eligible"])


if __name__=="__main__":
    main()
