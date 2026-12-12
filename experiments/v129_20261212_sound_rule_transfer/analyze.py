"""Verify coverage and score controlled lookup, opposite event and composition."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load

SEED = 1291212


def odds(logits, row):
    return float(np.logaddexp(*logits[2*row:2*row+2])
                 - np.logaddexp(*logits[2*(1-row):2*(1-row)+2]))


def main():
    counts = defaultdict(list)
    paired = defaultdict(list)
    for block, items in load(HERE, "omni"):
        quiet = {key(j): r for j,r in items if j["mode"] == "silence"}
        for j, r in items:
            if j["mode"] == "silence":
                continue
            event = j["gold"] // 2
            top = r["top"].strip().casefold() == j["labels"][j["gold"]].casefold()
            margin = odds(r["logits"], event)
            col = np.argmax(r["logits"]) % 2 == j["shift"]
            counts[j["task"], j["mode"], block["pair"]].append((top, margin>0, col, margin))
            if j["mode"] == "sound":
                b = odds(quiet[key(j)]["logits"], event)
                paired[j["task"], block["pair"]].append((b, margin))
    assert sum(map(len, counts.values())) == 10560
    report = {"n": 13200, "scores": {}, "silence_controls": {}}
    rng = np.random.default_rng(SEED)
    for op, mode in sorted({(o,m) for o,m,_ in counts}):
        xs = [np.asarray(v) for (o,m,_),v in counts.items() if (o,m) == (op,mode)]
        x = np.array([v.mean(axis=0) for v in xs])
        ci = np.quantile(x[rng.integers(len(x), size=(5000,len(x)))].mean(axis=1), [.025,.975],axis=0)
        report["scores"][f"{op}/{mode}"] = dict(zip(("name_accuracy", "event_accuracy", "shift_accuracy",
                                                    "event_log_odds"), x.mean(axis=0)),
                                                n=sum(map(len,xs)), event_pair_ci=ci.T.tolist())
    for op in sorted({o for o,_ in paired}):
        x = np.concatenate([v for (o,_),v in paired.items() if o == op])
        b, m = x.T
        wrong = b < 0
        weak = wrong & (b >= -1)
        report["silence_controls"][op] = dict(n=len(b), n_wrong=int(wrong.sum()),
            frac_recovered=float(np.mean(m[wrong]>0)),
            n_weak_wrong=int(weak.sum()),
            frac_weak_recovered=float(np.mean(m[weak]>0)),
            mean_evidence=float((m-b).mean()))
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


def key(j):
    return tuple(j[k] for k in ("task","table","row_order","col_order","shift"))


if __name__ == "__main__":
    main()
