"""Compare the same layer windows under path removal and restoration."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def summarize(split, batches):
    files = sorted((ROOT / "results").glob(f"{split}-*.json"))
    assert len(files) == batches
    conditions = defaultdict(dict)
    for file in files:
        saved = json.loads(file.read_text())
        assert saved["checks"]["full"] == 0.
        for row in saved["rows"]:
            key = row["source"], row["order"], row["mapping"]
            assert key not in conditions[row["donor"]]
            conditions[row["donor"]][key] = row
    keys = sorted(conditions["X"])
    assert len(keys) == batches * 8 and all(set(c) == set(keys) for c in conditions.values())
    sign = np.array([(-1)**(k[1]+k[2]) for k in keys])
    tops = {k: np.array([rows[id_]["top"] for id_ in keys]) for k, rows in conditions.items()}
    score = {k: np.array([rows[id_]["logits"][0] - rows[id_]["logits"][1] for id_ in keys]) * sign
             for k, rows in conditions.items()}
    eligible = (tops["X"] == np.where(sign > 0, 32, 33)) & (tops["Y"] == np.where(sign > 0, 33, 32))
    retained = {k: int((eligible & (v == tops["Y"])).sum()) for k, v in tops.items()}
    n = batches * 2
    assert len({k[0] for k in keys}) == n
    draws = np.random.default_rng(2131214).integers(n, size=(2000,n))
    def stats(values):
        speaker = values.reshape(n, 4).mean(1)
        return dict(mean=float(speaker.mean()), ci=np.quantile(speaker[draws].mean(1), [.025,.975]).tolist())
    output = dict(n=n, eligible=int(eligible.sum()), flipped=retained, scores={k: stats(v) for k,v in score.items()},
                  contrasts={})
    for label in ("window", "24", "25", "26", "27"):
        output["contrasts"][label] = dict(
            removal=stats(score[f"remove_{label}"] - score["relay"]),
            restoration=stats(score["full"] - score[f"restore_{label}"]))
    return output


def main():
    results = dict(dev=summarize("dev", 8), heldout=summarize("heldout", 16))
    with (ROOT / "summary.json").open("x") as outfile:
        json.dump(results, outfile, indent=2)
        outfile.write("\n")
    for split, info in results.items():
        print(split, info["eligible"], info["flipped"], info["contrasts"])


if __name__ == "__main__":
    main()
