"""Paired comparison with the existing full table and matched rule placements."""
from collections import defaultdict
import json
from pathlib import Path
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = next(HERE.parent.glob("v151_*"))
helpers = run_path(str(next(HERE.parent.glob("v150_*/analyze.py"))))
load, score, fields = (helpers[k] for k in ("load", "score", "FIELDS"))
FORMS = ("full_table", "grouped_sentence", "four_conditions")
MODES = ("text", "sound")
PLACEMENTS = ("target_first", "rules_first")


def collect(folder, model, records, metadata):
    for block, rows in load(folder, model):
        for job, row in rows:
            if job["task"] not in FORMS:
                continue
            index = (block["id"], job["table"], job["row_order"], job["shift"], job["event"], job["mode"])
            invariant = (job["waves"], job["labels"], job["gold"], job["col_order"], block["pair"])
            assert metadata.setdefault(index, invariant) == invariant
            records[index][job["placement"], job["task"]] = score(job, row)


def summarize(model):
    records, metadata = defaultdict(dict), {}
    collect(BASE, model, records, metadata)
    collect(HERE, model, records, metadata)
    by_pair = defaultdict(list)
    for index, group in records.items():
        assert len(group) == 6
        by_pair[index[-1], metadata[index][-1]].append(
            [[group[p,f] for f in FORMS] for p in PLACEMENTS])
    means = np.array([[np.mean(by_pair[mode, pair],axis=0) for pair in range(11)] for mode in MODES])
    assert len(records) == 352 and all(len(v) == 16 for v in by_pair.values())
    rng = np.random.default_rng(1521212)
    draw = rng.integers(11, size=(5000,11))
    result = dict(n_per_arm=176, scores={}, effect={}, gap_reduction={})
    for p, placement in enumerate(PLACEMENTS):
        for f, form in enumerate(FORMS):
            delta = means[:,:,p,f] - means[:,:,p,0]
            for m, mode in enumerate(MODES):
                key = f"{placement}/{form}/{mode}"
                result["scores"][key] = dict(zip(fields, means[m,:,p,f].mean(axis=0)))
                boot = delta[m,draw].mean(axis=1)
                result["effect"][key] = dict(
                    average=dict(zip(fields,delta[m].mean(axis=0))),
                    cluster_ci=dict(zip(fields,np.quantile(boot,[.025,.975],axis=0).T.tolist())))
            gap = delta[1] - delta[0]
            result["gap_reduction"][f"{placement}/{form}"] = {
                "name": float(gap[:,0].mean()),
                "ci": np.quantile(gap[draw,0].mean(axis=1),[.025,.975]).tolist()}
    return result


if __name__ == "__main__":
    for model in ("omni", "audio"):
        result = summarize(model)
        (HERE / f"results_{model}.json").write_text(json.dumps(result, indent=2)+"\n")
        print(model, {k: round(v["name"]*100,1) for k,v in result["scores"].items()})
