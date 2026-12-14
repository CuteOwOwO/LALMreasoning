"""Paired contrasts across equal-length downstream K/V replacement windows."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def analyze(split, batches):
    files = sorted((ROOT / "results").glob(f"{split}-*.json"))
    assert len(files) == batches
    worlds = defaultdict(dict)
    for p in files:
        raw = json.loads(p.read_text())
        assert max(raw["checks"].values()) == 0.
        for row in raw["rows"]:
            key = row["source"], row["order"], row["mapping"]
            assert key not in worlds[row["donor"]]
            worlds[row["donor"]][key] = row
    keys = sorted(worlds["X"])
    assert len(keys) == batches * 8 and all(set(w) == set(keys) for w in worlds.values())
    n = len(keys) // 4
    assert len({k[0] for k in keys}) == n
    direction = np.array([(-1)**(k[1] + k[2]) for k in keys])
    tops = {name: np.array([rows[k]["top"] for k in keys]) for name, rows in worlds.items()}
    values = {name: np.array([rows[k]["logits"][0] - rows[k]["logits"][1] for k in keys]) * direction
              for name, rows in worlds.items()}
    eligible = (tops["X"] == np.where(direction > 0, 32, 33)) & (tops["Y"] == np.where(direction > 0, 33, 32))
    draws = np.random.default_rng(2121214).integers(n, size=(2000, n))
    def summarize(values):
        source = values.reshape(n, 4).mean(1)
        return dict(mean=float(source.mean()), ci=np.quantile(source[draws].mean(1), [.025, .975]).tolist())
    summary = {}
    for name, vals in values.items():
        summary[name] = dict(score=summarize(vals), attenuation=summarize(vals-values["relay"]),
                             flips=int((eligible & (tops[name] == tops["Y"])).sum()), eligible=int(eligible.sum()))
    contrasts = {f"middle_vs_{other}": summarize(values["middle"] - values[other]) for other in ("early", "late")}
    contrasts["qm_interaction"] = summarize(values["qm"] - values["question"] - values["mapping"] + values["relay"])
    return dict(n=n, conditions=summary, comparisons=contrasts)


def main():
    result = {"dev": analyze("dev", 32), "heldout": analyze("heldout", 16)}
    with (ROOT / "summary.json").open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    for split, vals in result.items():
        print(split, vals)


if __name__ == "__main__":
    main()
