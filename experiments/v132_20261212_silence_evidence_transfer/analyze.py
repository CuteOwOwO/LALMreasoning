"""Test additive evidence models trained only on direct lookup."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load, recognition


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def event_odds(result, event):
    values = result["logits"]
    return float(np.logaddexp(*values[2*event:2*event+2])
                 - np.logaddexp(*values[2*(1-event):2*(1-event)+2]))


def read():
    recog = {}
    for block, items in load(next(HERE.parent.glob("v126_*")), "omni"):
        for event, target in enumerate(block["targets"]):
            margins = recognition(items, event)
            recog[target["id"]] = np.mean([margins["sound", i] for i in (0, 1)])
    for block, items in load(next(HERE.parent.glob("v129_*")), "omni"):
        def key(j):
            return tuple(j[k] for k in ("task", "table", "row_order", "col_order", "shift"))
        blank = {key(j): p for j, p in items if j["mode"] == "silence"}
        for job, row in items:
            if job["mode"] != "sound":
                continue
            target = block["targets"][job["event"]]["id"]
            event = job["gold"] // 2
            yield (block["pair"], job["table"], job["task"], event_odds(blank[key(job)], event),
                   recog[target], event_odds(row, event))


def main():
    pair, table, task, blank, rec, obs = map(np.asarray, zip(*read()))
    assert len(obs) == 5280
    y = sigmoid(obs)
    report = {}
    candidates = {
        "silence": ([0.0], [0.0]),
        "constant": (np.arange(0, 8.01, .1), [0.0]),
        "recognition": ([0.0], np.arange(0, 2.01, .05)),
        "constant_and_recognition": (np.arange(0, 8.01, .1), np.arange(0, 2.01, .05)),
    }
    for name, (intercepts, scales) in candidates.items():
        predicted = np.full(len(y), np.nan)
        folds = {}
        for p in np.unique(pair):
            train = (pair != p) & (table == 0) & (task == "direct")
            test = (pair == p) & (table == 1)
            best = min((float(np.mean((sigmoid(blank[train] + a + w*rec[train]) - y[train])**2)), a, w)
                       for a in intercepts for w in scales)
            _, a, w = best
            folds[str(p)] = [float(a), float(w)]
            predicted[test] = sigmoid(blank[test] + a + w*rec[test])
        scored = {}
        for op in np.unique(task):
            for name_mask, mask in {"all": np.ones(len(y), dtype=bool), "quiet_wrong": blank < 0,
                                    "quiet_wrong_small": (blank < 0) & (blank >= -1)}.items():
                sel = (task == op) & mask & np.isfinite(predicted)
                if not sel.any():
                    continue
                positive = obs[sel] > 0
                guessed = predicted[sel] > .5
                scored[f"{op}/{name_mask}"] = dict(
                    n=int(sel.sum()), mse=float(np.mean((predicted[sel] - y[sel])**2)),
                    agreement=float(np.mean(guessed == positive)),
                    observed_gold_rate=float(positive.mean()), predicted_gold_rate=float(guessed.mean()),
                    recall=float(guessed[positive].mean()) if positive.any() else None,
                    specificity=float((~guessed[~positive]).mean()) if (~positive).any() else None,
                    mean_gold_probability_shift=float(np.mean(y[sel] - sigmoid(blank[sel]))))
        report[name] = dict(folds=folds, scored=scored)
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    for model, d in report.items():
        print(model, {op: round(o["mse"], 4) for op, o in d["scored"].items()})


if __name__ == "__main__":
    main()
