"""Reconstruct nine cells per anchor on the previously observed v209 grid."""
from collections import defaultdict
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
V209 = next(ROOT.parent.glob("v209_*"))
LEVELS = (-500, -250, 250, 500)


def evaluate(actual, top, pred, anchor, source_index, boot, subset):
    actual = actual[subset]
    top = top[subset]
    anchor = anchor[subset]
    pred = {key: values[subset] for key, values in pred.items()}
    error = {key: (values - actual) ** 2 for key, values in pred.items()}
    counts = np.bincount(source_index[subset], minlength=32)
    diff = np.bincount(source_index[subset], weights=error["add"] - error["stronger"], minlength=32)
    boot_mean = diff[boot].sum(1) / counts[boot].sum(1)
    return dict(
        n=len(actual), r2_delta=float(1 - error["add"].mean() / np.var(actual - anchor)),
        mse_difference_ci=np.quantile(boot_mean, [.025, .975]).tolist(),
        methods={key: dict(rmse=float(np.sqrt(err.mean())),
                           matches=int((np.where(pred[key] > 0, 32, np.where(pred[key] < 0, 33, -1)) == top).sum()))
                 for key, err in error.items()})


def main():
    cases = defaultdict(dict)
    hashes = {}
    for file in sorted((V209 / "joint").glob("*.jsonl")):
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        for r in map(json.loads, file.read_text().splitlines()):
            case = cases[r["source"], r["order"], r["mapping"]]
            cell = r["q"], r["m"]
            assert cell not in case
            d = r["logits"][0] - r["logits"][1]
            assert d == r["d"]
            case[cell] = d, r["top"]
    assert len(cases) == 128
    assert len({key[0] for key in cases}) == 32
    assert all(set(case) == set(product(LEVELS, repeat=2)) for case in cases.values())
    indices = {source: i for i, source in enumerate(sorted({key[0] for key in cases}))}
    boot = np.random.default_rng(2101214).integers(32, size=(2000, 32))
    summaries = {}
    for q0, m0 in product(LEVELS, repeat=2):
        records = []
        for key, case in sorted(cases.items()):
            anchor = case[q0, m0][0]
            for q, m in product(LEVELS, repeat=2):
                if q == q0 or m == m0:
                    continue
                solo_q, solo_m = case[q, m0][0], case[q0, m][0]
                stronger = solo_q if abs(solo_q - anchor) >= abs(solo_m - anchor) else solo_m
                actual, top = case[q, m]
                records.append((actual, top, solo_q + solo_m - anchor, stronger, solo_q, solo_m,
                                anchor, indices[key[0]], q * m < 0))
        actual, top, add, stronger, q, m, ref, source, conflict = np.array(records).T
        preds = dict(add=add, stronger=stronger, q=q, m=m, anchor=ref)
        obs = (actual, top, preds, ref, source.astype(int), boot)
        summaries[f"{q0},{m0}"] = dict(all=evaluate(*obs, np.ones(len(actual), dtype=bool)),
                                       conflict=evaluate(*obs, conflict.astype(bool)))
    with (ROOT / "summary.json").open("x") as out:
        json.dump(dict(seed=2101214, source_sha=hashes, anchors=summaries), out, indent=2)
        out.write("\n")
    for a, summary in summaries.items():
        print(a, [(group, round(s["methods"]["add"]["rmse"], 4), round(s["methods"]["stronger"]["rmse"], 4),
                   s["methods"]["add"]["matches"], s["n"], round(s["r2_delta"], 4)) for group, s in summary.items()])


if __name__ == "__main__":
    main()
