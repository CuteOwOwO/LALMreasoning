"""Score alternating donor rules independently of baseline letter bias."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def ci(values):
    a = np.asarray(values)
    ix = np.random.default_rng(2431214).integers(len(a), size=(5000, len(a)))
    return [float(a.mean()), *np.quantile(a[ix].mean(1), [.025, .975]).tolist()]


def run():
    folder = ROOT/"voxtral"
    groups = defaultdict(dict)
    for r in map(json.loads, (folder/"predictions.jsonl").read_text().splitlines()):
        key = r["source"], r["candidate_order"], r["mapping"], r["order"], r["donor_mapping"]
        assert key not in groups[r["arm"]]
        groups[r["arm"]][key] = r
    summary = {}
    for arm, data in groups.items():
        if arm == "neutral":
            summary[arm] = dict(n=len(data), top_correct=sum(r["correct"]==r["top"] for r in data.values()))
            continue
        block = defaultdict(list)
        both = 0
        for source, order, early in sorted({k[:3] for k in data}):
            def record(analog, rule):
                return data[source, order, early, analog ^ order, rule]
            def margin(analog, rule):
                a,b = record(analog, rule)["logits"]
                return a-b
            d0, d1 = [margin(0, rule)-margin(1, rule) for rule in (0,1)]
            block[source].append((d0,d1))
            both += sum(all(record(analog, rule)["top"] == record(analog, rule)["correct"] for rule in (0,1))
                        for analog in (0,1))
        effect = np.array(list(block.values()))
        summary[arm] = dict(n=len(data), top_correct=sum(r["correct"] == r["top"] for r in data.values()),
            both_correct=both, both_total=len(data)//2, rule_effect=ci(((effect[:,:,0]-effect[:,:,1])/2).mean(1)),
            D_mean=effect.mean(axis=(0,1)).tolist(),
            uniformly_rule_following=int(((effect[:,:,0]>0)&(effect[:,:,1]<0)).all(1).sum()))
    (folder/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
