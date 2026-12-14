"""Fit amplification on speakers 0–7 and apply it to speakers 8–26."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
pilot = next(ROOT.parent.glob("v248_*"))
heldout = next(ROOT.parent.glob("v249_*"))
spec = importlib.util.spec_from_file_location("four_way_analysis",pilot/"analyze.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def gather(model, baseline, test_layout='rule-first'):
    neutral = {(*a.key(r),r["condition"]):np.asarray(r["logits"])
               for r in a.read(ROOT / f"{model}-neutral{baseline}" / "scores.jsonl")}
    def join(path):
        return [(r,neutral[(*a.key(r),r["condition"])]) for r in a.read(path)
                if a.balanced(r) or r["mapping"]==a.LETTERS]
    return join(pilot/(model+"-final")/"scores.jsonl"), join(heldout/model/test_layout/"scores.jsonl")


def accuracy(rows, predictor):
    scores = defaultdict(list)
    for row,z0 in rows:
        winner = predictor(np.asarray(row["logits"]), z0)
        win = winner == winner.max()
        scores[row["speaker"]].append(win[a.LETTERS.index(row["correct"])]/win.sum())
    return a.interval(scores)


def performance(data, condition, predict):
    outcomes = {}
    for arm in ("identity","remapped"):
        rows = [(r,z0) for r,z0 in data if r["condition"]==condition and
                (r["mapping"]==a.LETTERS)==(arm=="identity")]
        outcomes[arm] = accuracy(rows,predict)
    return outcomes


def improvement(rows, condition, predictor, reference):
    paired = defaultdict(list)
    for r,b in rows:
        if r["condition"]!=condition or not a.balanced(r):
            continue
        z=np.asarray(r["logits"])
        correct=a.LETTERS.index(r["correct"])
        outcome=[]
        for fn in (predictor,reference):
            scores=fn(z,b)
            winning=scores==scores.max()
            outcome.append(winning[correct]/winning.sum())
        paired[r["speaker"]].append(outcome[0]-outcome[1])
    return a.interval(paired)


def main():
    result = {}
    for baseline in (0,1):
        for model in ("omni7b","omni"):
            dev,test = gather(model,baseline)
            candidates = (1,2,3,4,6)
            def objective(predict):
                return np.mean([v[0] for v in performance(dev,"audio",predict).values()])
            amp = max(candidates,key=lambda g:objective(lambda z,b:b+g*(z-b)))
            penalty = max((0,.5,1,2,3,4),key=lambda g:objective(lambda z,b:z-g*(b==b.max())))
            if model=="omni7b":
                transfer = amp
            arms = {
                "native":lambda z,b:z,
                "amplified":lambda z,b:b+amp*(z-b),
                "transfer":lambda z,b:b+transfer*(z-b),
                "default_only_penalty":lambda z,b:z-penalty*(b==b.max()),
            }
            result[f"{model}-neutral{baseline}"] = dict(amplification=amp, transfer=transfer, penalty=penalty,
                vs_native=improvement(test,"audio",arms["amplified"],arms["native"]),
                vs_default_penalty=improvement(test,"audio",arms["amplified"],arms["default_only_penalty"]),
                result={condition:{name:performance(test,condition,predict) for name,predict in arms.items()}
                        for condition in ("audio","text")})
        for layout in ("rephrased","reversed-clauses"):
            _, shifted = gather("omni",baseline,test_layout=layout)
            amplified = lambda z,b:b+transfer*(z-b)
            result[f"omni-{layout}-neutral{baseline}"] = dict(transfer=transfer, result={
                "native":performance(shifted,"audio",lambda z,b:z),
                "transferred":performance(shifted,"audio",amplified),
                "default_only_penalty":performance(shifted,"audio",lambda z,b:z-penalty*(b==b.max())),
            }, vs_native=improvement(shifted,"audio",amplified,lambda z,b:z))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
