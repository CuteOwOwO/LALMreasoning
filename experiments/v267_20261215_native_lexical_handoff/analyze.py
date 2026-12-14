"""Analyze clean-donor lexical handoff at the recording pair level."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(folder):
    rows = defaultdict(dict)
    files = sorted(folder.glob("[0-9][0-9].json"))
    assert len(files) == 16, len(files)
    for file in files:
        for row in json.loads(file.read_text())["rows"]:
            key = (row["source"], row["order"], row["mapping"])
            assert key not in rows[row["arm"]]
            rows[row["arm"]][key] = row
    return rows


def main(model):
    folder = ROOT / model
    rows = load(folder)
    reference = load(next(ROOT.parent.glob("v233_*")) / model / "heldout")
    keys = sorted(rows["X"])
    assert len(keys) == 64 and keys == sorted(reference["X"])
    signs = np.array([(-1)**(order+mapping) for _, order, mapping in keys])
    rng = np.random.default_rng(2671215)
    draws = rng.integers(16, size=(5000, 16))

    def info(v):
        means = v.reshape(16, 4).mean(axis=1)
        return dict(mean=float(means.mean()), ci=np.quantile(means[draws].mean(axis=1), [.025, .975]).tolist())

    def arrays(group):
        scores = {}
        choices = {}
        for arm, seq in group.items():
            assert sorted(seq) == keys
            scores[arm] = np.array([seq[key]["logits"][0]-seq[key]["logits"][1] for key in keys]) * signs
            choices[arm] = np.array([seq[key]["top"] for key in keys])
        return scores, choices

    value, top = arrays(rows)
    ref_value, ref_top = arrays(reference)
    for arm in ("X", "Y"):
        assert (top[arm] == ref_top[arm]).all()
        assert np.array_equal(value[arm], ref_value[arm])
    eligible = ((top["X"] == np.where(signs > 0, "A", "B"))
                & (top["Y"] == np.where(signs > 0, "B", "A")))
    recovery = {}
    for k in ("window", "all", "earlier", "later"):
        if k in rows:
            recovery[k] = dict(effect=info(value["X"]-value[k]),
                               flips=int((eligible & (top[k] == top["Y"])).sum()))
    full_effect = recovery["all"]["effect"]["mean"]
    summary = dict(eligible=int(eligible.sum()), conditions=recovery,
                   window_share=recovery["window"]["effect"]["mean"] / full_effect if full_effect else None,
                   window_vs={control: info(value[control]-value["window"])
                              for control in ("earlier", "later") if control in rows})
    with (folder / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
