"""Compare unfitted RMS single-span effects across the two prompt orders."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from math import sqrt

ROOT=Path(__file__).resolve().parent


def measure(path):
    rows=list(map(json.loads,path.read_text().splitlines()))
    def key(r):
        return tuple(r[k] for k in ("source","order","mapping","task"))
    def d(r):
        return r["logits"][0]-r["logits"][1]
    baseline={key(r):d(r) for r in rows if r["q"]==r["m"]=="X"}
    assert len(baseline)==256
    values=defaultdict(list)
    for r in rows:
        for k in ("q","m"):
            if r[k]!="X":
                values[r["task"],k].append(d(r)-baseline[key(r)])
    return {task: {span:sqrt(mean(x*x for x in values[task,span])) for span in ("q","m")}
            for task in ("pitch","rate")}


if __name__=="__main__":
    reference=next(ROOT.parent.glob("v219_*"))
    print(json.dumps({"question_first":measure(reference/"solo.jsonl"),
                      "mapping_first":measure(ROOT/"solo.jsonl")},indent=2))
