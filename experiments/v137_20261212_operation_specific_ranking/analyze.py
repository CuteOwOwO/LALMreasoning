"""Test whether operation-specific selection transfers better than a shared score."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v131_*"))))
from analyze import V126, V129, centered, load_outcomes, pair_indices
from cohort import load, recognition

SEED = 1371212
V136 = next(HERE.parent.glob("v136_*"))


def explicit_outcomes():
    values = defaultdict(list)
    text = defaultdict(list)
    for block, items in load(V136, "omni"):
        for job, row in items:
            if job["mode"] == "silence":
                continue
            event = job["gold"] // 2
            logits = row["logits"]
            margin = np.logaddexp(*logits[2*event:2*event+2]) - np.logaddexp(*logits[2*(1-event):2*(1-event)+2])
            if job["mode"] == "sound":
                values[block["targets"][job["event"]]["id"], job["task"]].append(margin)
            else:
                text[job["task"]].append(row["top"].strip().casefold() ==
                                         job["labels"][job["gold"]].casefold())
    return values, {k: float(np.mean(v)) for k, v in text.items()}


def selective_gain(pick, shared, outcome):
    return float(np.mean((np.sign(pick) - np.sign(shared)) * outcome / 2))


def main(explicit):
    ops, data, _, text = load_outcomes(True)
    if explicit:
        alternate, text = explicit_outcomes()
    entries = []
    for b, rows in load(V126, "omni"):
        for e, t in enumerate(b["targets"]):
            if explicit and (t["id"], "direct") not in alternate:
                continue
            margins = recognition(rows, e)
            entries.append((b["pair"], t["category"], t["id"],
                            min(margins["sound", r] for r in (0, 1)) >= np.log(9)))
    pairs, concepts, ids, high = map(np.asarray, zip(*entries))
    a = np.column_stack([[np.mean(data[k, 0, op]) for k in ids] for op in ops])
    b = np.column_stack([[np.mean(alternate[k, op] if explicit else data[k, 1, op])
                          for k in ids] for op in ops])
    centered_a = centered(a, concepts)
    z = centered_a / np.maximum(centered_a.std(axis=0), 1e-12)
    shared = z.mean(axis=1)
    i, j = pair_indices(concepts)
    keep = high[i] & high[j]
    i, j = i[keep], j[keep]
    in_a = a[i] - a[j]
    in_b = b[i] - b[j]
    shared_diff = shared[i]-shared[j]
    clusters = np.unique(pairs)
    rng = np.random.default_rng(SEED)
    result = dict(raw_operation_correlations_A=np.corrcoef(a.T).tolist(),
                  raw_operation_correlations_B=np.corrcoef(b.T).tolist(),
                  centered_operation_correlations_A=np.corrcoef(centered_a.T).tolist(),
                  centered_operation_correlations_B=np.corrcoef(centered(b, concepts).T).tolist(), text=text, n_sources=len(ids), n_high=int(high.sum()), n_pairs=len(i), per_op={}, contrasts={})
    for k, op in enumerate(ops):
        d = (np.sign(in_a[:,k])-np.sign(shared_diff))*in_b[:,k]/2
        bucket = [d[pairs[i] == p].mean() for p in clusters if (pairs[i] == p).any()]
        boot = rng.choice(bucket, size=(5000, len(bucket))).mean(axis=1)
        result["per_op"][op] = dict(gain=selective_gain(in_a[:,k], shared_diff, in_b[:,k]),
                                    gain_macro=float(np.mean(bucket)),
                                    interval=np.quantile(boot, [.025,.975]).tolist())
    partitions = [np.flatnonzero((concepts == c) & high) for c in np.unique(concepts)]
    for k, l in combinations(range(len(ops)), 2):
        opposite = ((in_a[:,k] * in_a[:,l]) < 0)
        strong = opposite & (np.minimum(abs(in_a[:,k]), abs(in_a[:,l])) >= .5)
        concordant = (in_a[:,k]*in_b[:,k] > 0) & (in_a[:,l]*in_b[:,l] > 0)
        n_confirmed = int((strong & concordant).sum())
        null = []
        for _ in range(2000):
            idx = np.arange(len(ids))
            for g in partitions:
                idx[g] = rng.permutation(g)
            perm = b[idx[i]]-b[idx[j]]
            null.append(np.count_nonzero(strong & (in_a[:,k]*perm[:,k]>0) & (in_a[:,l]*perm[:,l]>0)))
        result["contrasts"][f"{ops[k]}/{ops[l]}"] = dict(
            opposite_A=int(opposite.sum()), confirmed=int((opposite & concordant).sum()),
            strong_A=int(strong.sum()), confirmed_strong_A=n_confirmed,
            strong_both=int((strong & concordant & (np.minimum(abs(in_b[:,k]), abs(in_b[:,l])) >= .5)).sum()),
            perm_p=float((1 + sum(v >= n_confirmed for v in null))/(1+len(null))))
    path = HERE / ("explicit.json" if explicit else "results.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "explicit")
