"""Summarize paired intervention contrasts at the speaker level."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def load(root):
    conditions = defaultdict(dict)
    files = sorted((root / "results").glob("*.json"))
    assert len(files) == 16, len(files)
    for file in files:
        for row in json.loads(file.read_text())["rows"]:
            key = (row["source"], row["order"], row["mapping"])
            group = conditions[row["donor"]]
            assert key not in group
            group[key] = row
    keys = sorted(next(iter(conditions.values())))
    assert all(sorted(rows) == keys for rows in conditions.values())
    return conditions, keys


def analyze(root, mode):
    conditions, keys = load(root)
    signs = np.array([(-1)**(order + mapping) for _, order, mapping in keys])
    speakers = sorted({source for source, _, _ in keys})
    assert len(speakers) == 32
    per_speaker = lambda x: x.reshape(len(speakers), -1).mean(axis=1)
    rng = np.random.default_rng(2611215)
    draws = rng.integers(len(speakers), size=(5000, len(speakers)))

    def stats(x):
        values = per_speaker(x)
        return dict(mean=float(values.mean()), ci=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())

    logits = {k: np.array([rows[key]["logits"] for key in keys]) for k, rows in conditions.items()}
    score = {k: (z[:, 0] - z[:, 1]) * signs for k, z in logits.items()}
    tops = {k: np.array([rows[key]["top"] for key in keys]) for k, rows in conditions.items()}
    eligible = (tops["X"] == np.where(signs > 0, 32, 33)) & (tops["Y"] == np.where(signs > 0, 33, 32))
    checks = {k: dict(score=stats(s), shift_toward_y=stats(score["X"] - s),
                      flips=int(np.sum(eligible & (tops[k] == tops["Y"]))))
              for k, s in score.items()}
    summary = dict(speakers=len(speakers), eligible=int(eligible.sum()), conditions=checks)
    def value(first, second, fixed):
        return score[f"stage_{first}_{second}_{fixed}"]

    contrasts = {}
    for factor in ("V", "K", "KV"):
        natural = value(factor, factor, 0)
        fixed = value(factor, factor, 1)
        alone_natural = value(factor, "0", 0)
        alone_fixed = value(factor, "0", 1)
        base_for_factor = score["X"]
        contrasts[factor] = dict(
            full_query_effect=stats(fixed - natural),
            query_effect_after_l26_patch=stats(alone_fixed - alone_natural),
            update_dependent_l27_patch=stats((fixed - natural) - (alone_fixed - alone_natural)),
            l26_without_l27_donor=stats(base_for_factor - alone_natural),
            l27_without_l26_donor=stats(base_for_factor - value("0", factor, 0)),
        )
    summary["contrasts"] = contrasts
    with (root / "summary.json").open("x") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), sys.argv[2])
