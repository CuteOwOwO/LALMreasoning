"""Summarize window effects with identical source bootstrap resamples."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v188_*"))
spec = importlib.util.spec_from_file_location("v188_analysis", PARENT/"analyze.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def main():
    plan = prior.read(ROOT/"windows.json")
    scores, keys, depth, clean, boot, _ = prior.clean_only()
    packets = sorted(ROOT.glob("results_*/*.jsonl"))
    assert [p.name for p in sorted(packets,key=lambda p:p.name)] == [f"{i:03}.jsonl" for i in range(32)]
    indexed = prior.indexed([r for p in packets for r in prior.lines(p)],
                          lambda r:(r["source"],r["order"],r["mapping"],r["arm"]))
    assert len(indexed) == len(keys)*len(plan["arms"])
    matching = [
        clean[(*k,"X",depth)]["top"] == (32,33)[k[1]^k[2]]
        and clean[(*k,"Y",depth)]["top"] == (32,33)[1^k[1]^k[2]]
        for k in keys
    ]
    reference = {"clean_X":prior.info(scores["X"],boot),"clean_Y":prior.info(scores["Y"],boot)}
    estimates = {}
    per_source = {}
    for arm in plan["arms"]:
        name = arm["name"]
        rows = [indexed[(*k,name)] for k in keys]
        assert all(r["donor"] == arm["donor"] for r in rows)
        x = prior.margins(rows)
        per_source[name] = x
        flips = sum(r["top"] == clean[(*k,"Y",depth)]["top"]
                    for k,r,ok in zip(keys,rows,matching,strict=True) if ok)
        estimates[name] = dict(margin=prior.info(x,boot), shift_from_X=prior.info(x-scores["X"],boot),
                               flips=int(flips), eligible=int(sum(matching)))
    contrasts = {}
    for a,b,label in plan["contrasts"]:
        contrasts[label] = prior.info(per_source[a]-per_source[b],boot)
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(reference=reference, arms=estimates, contrasts=contrasts),f,indent=2)
        f.write("\n")
    for name, row in estimates.items():
        print(name, round(row["margin"]["mean"],5), row["margin"]["ci"], row["flips"], row["eligible"])


if __name__=="__main__":
    main()
