"""Aggregate balanced episodes at their class-pair sampling unit."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ("David", "Ben")
MODES = ("text", "sound")


def correct(row):
    a, b = row["logits"]
    if a == b:
        return 0.5
    return float(int(b > a) == row["gold"])


def main():
    groups = defaultdict(list)
    checks = defaultdict(list)
    inverses = defaultdict(list)
    all_sources = []
    for path in sorted(HERE.glob("block_*.json")):
        block = json.loads(path.read_text())
        pair, rep = block["pair"], block["rep"]
        all_sources.extend(x["source"] for x in block["examples"] + block["targets"])
        for row in block["results"]:
            row.update(pair=pair, rep=rep)
            assert np.isfinite(row["logits"] + row["probs"]).all()
            if row["kind"] != "assignment":
                checks[row["kind"]].append(row)
                continue
            groups[row["rules"], row["query"]].append(row)
            inverses[pair, rep, row["rules"], row["query"], row["t"], row["order"]].append(row)
    assert len(all_sources) == len(set(all_sources)) == 96
    assert len(inverses) == 384 and all({x["inv"] for x in rows} == {0, 1} for rows in inverses.values())
    assert sum(map(len, checks.values())) == 768
    draws = np.random.default_rng(841211).integers(0, 12, (2000, 12))

    def estimate(values):
        lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
        return dict(mean=values.mean(), interval=[lo, hi])

    scores = {}
    details = {}
    for (rules, query), rows in groups.items():
        assert len(rows) == 192
        means = [np.mean([correct(r) for r in rows if r["pair"] == pair]) for pair in range(12)]
        scores[rules, query] = np.array(means)
        paired = [v for k, v in inverses.items() if k[2:4] == (rules, query)]
        details[rules + "/" + query] = dict(
            accuracy=estimate(np.array(means)), n=len(rows), pair_means=means,
            both_inverses=sum(all(correct(r) == 1 for r in v) for v in paired), inverse_pairs=len(paired),
            gold_in_first_or_second_row=[np.mean([correct(r) for r in rows if (r["t"] ^ r["order"]) == j]) for j in range(2)],
            globally_correct=sum(r["top"] == NAMES[r["gold"]] for r in rows),
            ties=sum(correct(r) == .5 for r in rows))
    gaps = {m: scores[m, "text"] - scores[m, "sound"] for m in MODES}
    result = dict(rule_query=details, text_query_advantage={m: estimate(gaps[m]) for m in MODES},
                  interaction=estimate(gaps["text"] - gaps["sound"]), sources=len(all_sources),
                  checks={k: dict(n=len(v), accuracy=np.mean([correct(r) for r in v]),
                                  global_accuracy=np.mean([r["top"] == r["labels"][r["gold"]] for r in v]))
                          for k, v in checks.items()})
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    path = HERE / "summary.json"
    if path.exists():
        assert path.read_text() == output
    else:
        path.write_text(output)
    print(output)


if __name__ == "__main__":
    main()
