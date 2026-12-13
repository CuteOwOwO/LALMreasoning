"""Summarize preselected windows on the disjoint up/down cohort."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v188_*"))
spec = importlib.util.spec_from_file_location("v188_retained_analysis", PARENT/"analyze.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


def main(sensitivity=False):
    runtime = parent.read(ROOT/"runtime.json")
    cohort = parent.read(ROOT/"sources.json")
    keys = [(src,o,m) for src in cohort["ids"] for o,m in parent.PERMUTATIONS]
    assert len(keys) == 128
    rows = []
    maxerror = 0.
    for b in range(16):
        raw = parent.read(ROOT/"results"/f"{b:03}.json")
        rows.extend(raw["rows"])
        maxerror = max(maxerror, max(raw["errors"].values()))
    arms = ["clean_"+c for c in "XYC"]+[a["name"] for a in runtime["arms"]]
    indexed = parent.indexed(rows, lambda r:(r["source"],r["order"],r["mapping"],r["arm"]))
    assert len(indexed) == len(keys)*len(arms)
    boots = np.random.default_rng(1961214).integers(0,32,(2000,32))
    answer = (32,33)
    eligible = [
        indexed[(*k,"clean_X")]["top"] == answer[k[1]^k[2]]
        and indexed[(*k,"clean_Y")]["top"] == answer[k[1]^k[2]^1]
        for k in keys
    ]
    scores, summary = {}, {}
    for arm in arms:
        these = [indexed[(*k,arm)] for k in keys]
        s = parent.margins(these)
        scores[arm] = s
        flips = sum(r["top"] == indexed[(*k,"clean_Y")]["top"]
                    for k,r,ok in zip(keys, these, eligible, strict=True) if ok)
        summary[arm] = dict(margin=parent.info(s,boots),flips=flips,eligible=sum(eligible),
                            permutation_count=len(keys))
    assert np.array_equal(-scores["clean_X"], scores["clean_Y"])
    assert maxerror == 0.
    acoustics = {}
    for label, h, l in (("X","hl","ll"),("C","hh","lh")):
        estimates = [(s["clips"][h]["f0"],s["clips"][l]["f0"]) for s in cohort["rows"]]
        gaps = [1200*np.log2(a/b) for a,b in estimates if a is not None and b is not None]
        acoustics[label] = dict(observed=len(gaps),positive=int(np.sum(np.array(gaps)>0)),
                                median_cents=float(np.median(gaps)))
    contrasts = {f"Y_mid_minus_{c}":parent.info(scores["Y_mid"]-scores[c],boots)
                 for c in ("Y_early","Y_late","C_mid")}
    if sensitivity:
        c_good = np.array([
            r["clips"]["hh"]["f0"] is not None and r["clips"]["lh"]["f0"] is not None
            and r["clips"]["hh"]["f0"] > r["clips"]["lh"]["f0"]
            for r in cohort["rows"]
        ])
        n = int(c_good.sum())
        resamples = np.random.default_rng(1961214).integers(0,n,(2000,n))
        report = dict(n=n, excluded=[s for s,m in zip(cohort["ids"],c_good,strict=True) if not m],
                      arms={a:parent.info(v[c_good],resamples) for a,v in scores.items()})
        with (ROOT/"sensitivity.json").open("x") as f:
            json.dump(report,f,indent=2)
            f.write("\n")
        for a in ("Y_mid","C_mid","Y_early","Y_late","Y_three"):
            print(a,report["arms"][a])
        return
    passed = (all(summary[c]["margin"]["mean"] > 0 for c in ("clean_X","clean_C"))
              and summary["Y_mid"]["margin"]["ci"][1] < 0
              and all(summary[c]["margin"]["ci"][0] > 0 for c in ("Y_early","Y_late","C_mid")))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(arms=summary,contrasts=contrasts,replicated=passed,
                       end_error=maxerror,row_count=len(indexed),acoustics=acoustics),f,indent=2)
        f.write("\n")
    for k,r in summary.items():
        print(k,round(r["margin"]["mean"],5),r["margin"]["ci"],r["flips"],r["eligible"])
    print("replicated",passed,"acoustics",acoustics)


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--sensitivity"])
    main(bool(sys.argv[1:]))
