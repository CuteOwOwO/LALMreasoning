"""Pair both answer mappings and analyze the target comparator."""
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(next(Path(__file__).resolve().parents[1].glob("v261_*"))))
from analyze import load

ROOT = Path(__file__).resolve().parent
MATERIAL = next(ROOT.parent.glob("v209_*"))
conditions, keys = load(ROOT)
manifest = {row["source"]: row for row in json.loads((MATERIAL / "manifest.json").read_text())["items"]}
speakers = sorted({source for source, _, _ in keys})
assert len(speakers) == 32
signs = np.array([(-1)**mapping for _, _, mapping in keys])
score = {k: (np.array([r[key]["logits"][0]-r[key]["logits"][1] for key in keys])*signs).reshape(-1, 2).mean(1)
         for k, r in conditions.items()}
draws = np.random.default_rng(2641215).integers(len(speakers), size=(5000, len(speakers)))


def report(s):
    return dict(mean=float(s.mean()), ci=np.quantile(s[draws].mean(1), [.025, .975]).tolist())


def f0(source, level, slot):
    return manifest[source]["bank"][str(level)]["f0"][slot]


tables = {}
for comparator in (250, 0, -250, -500):
    physical = np.array([f0(s, 0, 0) < f0(s, comparator, 1) < f0(s, 500, 0) for s in speakers])
    donors_valid = (score["clean_0_500"] > 0) & (score["clean_500_500"] > 0)
    pos_control = (score[f"clean_0_{comparator}"] < 0) & (score[f"clean_500_{comparator}"] > 0)
    qualified = physical & donors_valid & pos_control
    summary = dict(physical=int(physical.sum()), qualified=int(qualified.sum()), same_answer=int(donors_valid.sum()),
                   positive_control=report(score[f"clean_500_{comparator}"] - score[f"clean_0_{comparator}"]))
    for condition in ("fixed_handoff", "fixed_all", "matched_gap_handoff", "matched_gap_all", "first_audio"):
        low, high = (score[f"{condition}_{donor}_{comparator}"] for donor in (0, 500))
        valid = qualified
        if condition.startswith("matched_gap"):
            valid = physical & (score["clean_0_500"] > 0) & (score["clean_500_0"] > 0) & pos_control
        summary[condition] = dict(delta=report(high-low), low=report(low), high=report(high),
                                  qualified=int(valid.sum()),
                                  opposite_correct_within_qualified=int((valid & (low < 0) & (high > 0)).sum()))
    summary["fixed_high_first_vary_old_second"] = {
        width: report(score[f"fixed_{width}_500_{comparator}"] - score[f"matched_gap_{width}_500_{comparator}"])
        for width in ("handoff", "all")
    }
    tables[comparator] = summary
with (ROOT / "summary.json").open("x") as file:
    json.dump(tables, file, indent=2)
    file.write("\n")
