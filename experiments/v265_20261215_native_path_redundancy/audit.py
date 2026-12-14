"""Check format coverage and match the targeted layer cuts to the keep-all sham."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(next(ROOT.parent.glob("v261_*"))))
from analyze import load

conditions, keys = load(ROOT)
signs = np.array([(-1)**(order + mapping) for _, order, mapping in keys])
scores = {}
audit = {}
for arm, rows in conditions.items():
    diff = np.array([rows[key]["logits"][0] - rows[key]["logits"][1] for key in keys])
    scores[arm] = signs * diff
    audit[arm] = dict(choice_coverage=sum(rows[key]["top"] in (32, 33) for key in keys),
                      correct_given_forced_choice=int((diff * signs > 0).sum()))
draws = np.random.default_rng(2651215).integers(32, size=(5000, 32))
contrasts = {}
for arm in ("mask_1_0", "mask_window_24", "mask_window_26", "mask_window_28"):
    value = (scores["sham"] - scores[arm]).reshape(32, 4).mean(1)
    contrasts[arm] = dict(sham_minus_arm=float(value.mean()),
                          ci=np.quantile(value[draws].mean(axis=1), [.025, .975]).tolist())
with (ROOT / "audit.json").open("x") as file:
    json.dump(dict(arms=audit, sham_contrasts=contrasts), file, indent=2)
    file.write("\n")
