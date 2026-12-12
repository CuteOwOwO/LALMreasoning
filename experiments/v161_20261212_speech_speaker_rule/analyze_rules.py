"""Report direct and rule-based lexical and speaker matching by source pair."""
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v160_*"))))
from analyze import load, stats


def main():
    rng = np.random.default_rng(161)
    groups = defaultdict(list)
    effects = defaultdict(list)
    for block, outputs in load(HERE):
        data = defaultdict(dict)
        for job, row in outputs:
            assert np.isfinite(row["logits"]).all() and row["audio_tokens"] > 0
            task = job["kind"], job["task"], job["arm"]
            key = job["order"], job["target"]
            assert key not in data[task]
            data[task][key] = job, row
        for (kind, task, arm), values in data.items():
            assert len(values) == 4
            scores = defaultdict(dict)
            exact = []
            for (order, target), (job, row) in values.items():
                gold = job["gold"]
                exact.append(row["top"].strip() == job["labels"][gold])
                scores[target][gold] = row["logits"][0]-row["logits"][1]
            comparisons = [v[0]-v[1] for v in scores.values()]
            groups[kind, task, arm].append([np.mean(exact), np.mean([
                int(score > 0) + .5 * int(score == 0) for score in comparisons
            ]), np.mean(comparisons)])
        for kind, task in sorted({key[:2] for key in data}):
            direct = data[kind, task, "direct"]
            mapped = [data[kind, task, f"rule_{inverse}"] for inverse in (0, 1)]
            direct_accuracy = np.mean([r["top"].strip() == j["labels"][j["gold"]]
                                       for j, r in direct.values()])
            both_rule = []
            for key, (j, _) in direct.items():
                pair = [values[key] for values in mapped]
                assert all(job["waves"] == j["waves"] for job, _ in pair)
                assert pair[0][0]["gold"] == j["gold"] and pair[1][0]["gold"] != j["gold"]
                both_rule.append(all(r["top"].strip() == job["labels"][job["gold"]] for job, r in pair))
            rule_accuracy = np.mean([r["top"].strip() == job["labels"][job["gold"]]
                                     for arm in mapped for job, r in arm.values()])
            effects[kind, task].append([rule_accuracy, rule_accuracy-direct_accuracy, np.mean(both_rule)])
    table = {}
    for (kind, task, arm), values in groups.items():
        assert len(values) == 20
        table.setdefault(kind, {}).setdefault(task, {})[arm] = {
            name: stats(np.asarray(values)[:, i], rng)
            for i, name in enumerate(["accuracy", "paired_rank", "contrast"])
        }
    for (kind, task), values in effects.items():
        table[kind][task]["rule_combined"] = {
            name: stats(np.asarray(values)[:, i], rng)
            for i, name in enumerate(["accuracy", "minus_direct", "both_assignments_correct"])
        }
    (HERE/"summary_omni.json").write_text(json.dumps(table, indent=2)+"\n")
    for kind, tasks in table.items():
        for task, arms in tasks.items():
            print(kind, task, {a: round(v["accuracy"][0]*100, 1) for a, v in arms.items()})


if __name__ == "__main__":
    main()
