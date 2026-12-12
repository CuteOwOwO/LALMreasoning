"""Post-hoc held-pair-out threshold check using balanced labelled development pairs."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v164_*"))))
from prepare import unpack


def main():
    data = unpack(HERE)
    results = {}
    for arm in ("raw", "cue", "irrelevant"):
        groups = [[j for j in rows if j["arm"] == arm] for _, rows in data]
        correct = 0
        for i, test in enumerate(groups):
            training = [j["score"] for k, group in enumerate(groups) if k != i for j in group]
            # Balanced targets. The mean estimates an intercept from other pairs.
            threshold = np.mean(training)
            correct += sum(int(j["score"] < threshold) == j["gold"] for j in test)
        pooled = [j for group in groups for j in group]
        centered_delta = []
        for group in groups:
            centered_delta.append(np.mean([j["score"] for j in group if j["gold"] == 0])
                                  - np.mean([j["score"] for j in group if j["gold"] == 1]))
        results[arm] = dict(leave_pair_out_correct=int(correct), trials=len(pooled),
                            chose_a=sum(j["pred"] == 0 for j in pooled),
                            mean_a_minus_b=np.mean([j["score"] for j in pooled]),
                            mean_target_swap=np.mean(centered_delta))
    (HERE/"calibration.json").write_text(json.dumps(results, indent=2)+"\n")
    print(results)


if __name__ == "__main__":
    main()
