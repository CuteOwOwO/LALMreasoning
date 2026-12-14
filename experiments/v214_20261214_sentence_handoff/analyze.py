"""Paired per-speaker analysis of handoff intervention conditions."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def main(root):
    files = sorted((root / "results").glob("*.json"))
    assert len(files) == 16
    worlds = defaultdict(dict)
    for file in files:
        data = json.loads(file.read_text())
        assert data["checks"]["full"] == 0.
        for r in data["rows"]:
            key = r["source"], r["order"], r["mapping"]
            assert key not in worlds[r["donor"]]
            worlds[r["donor"]][key] = r
    keys = sorted(worlds["X"])
    assert len(keys) == 128 and all(set(v) == set(keys) for v in worlds.values())
    d = np.array([(-1) ** (x[1] + x[2]) for x in keys])
    scores = {w: np.array([v[k]["logits"][0] - v[k]["logits"][1] for k in keys]) * d for w, v in worlds.items()}
    tops = {w: np.array([v[k]["top"] for k in keys]) for w, v in worlds.items()}
    y_top = np.where(d > 0, 33, 32)
    good = (tops["X"] == np.where(d > 0, 32, 33)) & (tops["Y"] == y_top)
    n = int(good.sum())
    assert len({k[0] for k in keys}) == 32
    draws = np.random.default_rng(2141214).integers(32, size=(2000, 32))
    def info(x):
        ss = x.reshape(32, 4).mean(1)
        return dict(mean=float(ss.mean()), ci=np.quantile(ss[draws].mean(1), [.025,.975]).tolist())
    output = dict(eligible=n, source=32, conditions={}, contrasts={},
        gate=dict(x=int((scores["X"].reshape(32,4).mean(1)>0).sum()),
                  y=int((scores["Y"].reshape(32,4).mean(1)<0).sum())))
    for condition, s in scores.items():
        output["conditions"][condition] = dict(score=info(s), flips=int((good & (tops[condition] == y_top)).sum()))
        if condition.startswith("remove_"):
            output["contrasts"][condition] = info(s - scores["relay"])
        if condition.startswith("restore_"):
            output["contrasts"][condition] = info(scores["full"] - s)
    output["contrasts"]["relay"] = info(scores["X"] - scores["relay"])
    with (root / "summary.json").open("x") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print("gate", output["gate"], n)
    for key, value in output["conditions"].items():
        print(key, value["flips"], round(value["score"]["mean"],5), output["contrasts"].get(key,""))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
