"""Can robustness to counterevidence predict subsequent reasoning?"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v131_*"))))
from analyze import centered, compare, fit_predict, load_outcomes, pair_indices
from cohort import load

ARMS = ("neutral", "conflict", "congruent")


def main():
    operations, pooled, rescue, _ = load_outcomes(True)
    values = defaultdict(list)
    records = []
    for b, items in load(HERE, "omni"):
        for t in b["targets"]:
            records.append((b["pair"], t["category"], t["id"]))
        for j, r in items:
            margin = r["logits"][j["gold"]] - r["logits"][1-j["gold"]]
            values[b["targets"][j["event"]]["id"], j["arm"]].append(margin)
    pairs, concepts, ids = map(np.asarray, zip(*records))
    raw = np.asarray([[np.mean(values[k, arm]) for arm in ARMS] for k in ids])
    neutral, conflict, congruent = raw.T
    high = np.asarray([min(values[k, "neutral"]) >= np.log(9) for k in ids])
    baseline = centered(neutral[:, None], concepts)
    others = centered(np.column_stack([conflict, congruent]), concepts)
    i, j = pair_indices(concepts)
    good = high[i] & high[j]
    result = dict(mean_by_prompt=dict(zip(ARMS, raw.mean(axis=0))), n_high=int(high.sum()), operations={})
    for op in operations:
        a, b = [np.asarray([np.mean(pooled[k, table, op]) for k in ids]) for table in (0, 1)]
        r = np.asarray([np.mean(q) if (q := rescue[k, 1, op]) else np.nan for k in ids])
        scores = dict(neutral=neutral, conflict=conflict, erosion=conflict-neutral,
                      both_hints=(conflict+congruent)/2,
                      joint=fit_predict(pairs, centered(a, concepts), [baseline, others]))
        result["operations"][op] = {
            "all": {k: compare(v, b, r, i, j, pairs) for k, v in scores.items()},
            "high": {k: compare(v, b, r, i[good], j[good], pairs) for k, v in scores.items()},
        }
        print(op, {k: round(v["pairwise"], 3) for k,v in result["operations"][op]["high"].items()})
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["mean_by_prompt"])


if __name__ == "__main__":
    main()
