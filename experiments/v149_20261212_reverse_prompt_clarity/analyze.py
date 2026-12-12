"""Score paired reverse questions before and after clarifying the instruction."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load

BASE = next(HERE.parent.glob("v142_*"))


def item(block, job, row):
    key = block["id"], job["mode"], job["event"], job["row_order"], job["shift"]
    gold = job["gold"]
    assert gold == 2 * (1 - job["event"]) + job["shift"]
    labels = [name.casefold() for name in job["labels"]]
    word = row["top"].strip().casefold()
    cell = labels.index(word) if word in labels else -1
    flags = np.array([cell == gold, cell == (gold ^ 2),
                      cell >= 0 and cell // 2 == gold // 2,
                      cell >= 0 and cell % 2 == gold % 2], dtype=float)
    return key, flags


def main():
    results = defaultdict(list)
    original = {}
    for b, rows in load(BASE, "omni"):
        for j, r in rows:
            if j["task"] != "reverse" or j["mode"] == "silence":
                continue
            k, f = item(b, j, r)
            original[k] = f
            results["original", j["mode"], b["pair"]].append(np.stack([f, np.zeros(4)]))
    for b, rows in load(HERE, "omni"):
        for j, r in rows:
            k, f = item(b, j, r)
            results[j["task"], j["mode"], b["pair"]].append(np.stack([f, f-original[k]]))
    out = {}
    for task, mode in sorted({(t,m) for t,m,p in results}):
        values = [v for (t,m,p),v in sorted(results.items()) if (t,m)==(task,mode)]
        group = np.asarray([np.mean(v,axis=0) for v in values])
        assert len(group) == 11 and sum(map(len,values)) == 176
        rng = np.random.default_rng(1491212)
        boot = group[rng.integers(0,len(group),size=(5000,len(group)))].mean(axis=1)
        keys = ("exact_name", "direct_gold", "event_row", "shift_col")
        out[f"{task}/{mode}"] = dict(n=sum(map(len,values)), averages=dict(zip(keys,group[:,0].mean(axis=0))),
                                     gain_vs_original=dict(zip(keys,group[:,1].mean(axis=0))),
                                     paired_ci=np.quantile(boot[:,1],[.025,.975],axis=0).T.tolist())
        print(task, mode, out[f"{task}/{mode}"]["averages"])
    (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()
