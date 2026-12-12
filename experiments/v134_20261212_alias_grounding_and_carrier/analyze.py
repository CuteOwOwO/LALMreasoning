"""Compare genuine audio, spoken text and frozen self-selected handles."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load


def main():
    scores = defaultdict(list)
    choices = {}
    for block, items in load(HERE / "reasoning", "omni"):
        for job, out in items:
            index = block["targets"][job["event"]]["id"]
            choices[index] = (job["choice_correct"], job["independent"])
            gold = job["gold"]
            logits = out["logits"]
            event = gold // 2
            odds = np.logaddexp(*logits[2*event:2*event+2]) - np.logaddexp(*logits[2*(1-event):2*(1-event)+2])
            top = out["top"].strip().casefold() == job["labels"][gold].casefold()
            for group in ("all", "both_correct") if job["independent"] else ("all",):
                scores[group, job["task"], job["arm"], block["pair"]].append([odds > 0, top, odds])
    result = dict(n=len(choices), choice_correct=sum(x[0] for x in choices.values()),
                  both_correct=sum(x[1] for x in choices.values()), outcomes={})
    for group, op, arm in sorted({(g, t, a) for g, t, a, p in scores}):
        by_pair = [v for (g,t,a,p),v in scores.items() if (g,t,a) == (group,op,arm)]
        row, name, odds = np.mean(np.concatenate(by_pair), axis=0)
        result["outcomes"][f"{group}/{op}/{arm}"] = dict(row_acc=row, name_acc=name, odds=odds,
                                                        n=sum(map(len, by_pair)), n_event_pairs=len(by_pair))
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
