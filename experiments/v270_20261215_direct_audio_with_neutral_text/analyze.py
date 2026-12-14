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
    summary["choice_coverage"] = {key: int(np.isin(choice, (32, 33)).sum()) for key, choice in tops.items()}
    summary["accuracy"] = {key: int((choice == np.where(signs > 0, 32, 33)).sum()) for key, choice in tops.items()}
    contrasted = {live: score[f"read_X_{live}"] - score[f"read_Y_{live}"] for live in ("X", "Y", "Z")}
    summary["audio_sensitivity"] = {key: stats(value) for key, value in contrasted.items()}
    summary["neutral_text_change_in_direct_sensitivity"] = stats(contrasted["Z"] - contrasted["X"])
    with (root / "summary.json").open("x") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), sys.argv[2])
