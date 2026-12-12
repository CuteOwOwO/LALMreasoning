"""Score rule variants and compare paired samples by event pair."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load

FIELDS = ("name", "event", "shift", "outside")
SEED = 1501212


def score(job, row):
    gold = job["gold"]
    names = [name.casefold() for name in job["labels"]]
    word = row["top"].strip().casefold()
    pred = names.index(word) if word in names else -1
    return np.array([pred == gold, pred >= 0 and pred//2 == gold//2,
                     pred >= 0 and pred%2 == gold%2, pred < 0], dtype=float)


def summarize(folder, model):
    records = defaultdict(dict)
    for b, rows in load(folder, model):
        for j,r in rows:
            item = tuple(j[x] for x in ("event","table","row_order","shift"))
            cell = (j["task"], j.get("placement","original"), j["mode"])
            records[b["pair"],b["id"],item][cell] = score(j,r)
    cells = sorted(next(iter(records.values())))
    groups = defaultdict(list)
    for (pair, _, _), values in records.items():
        assert sorted(values) == cells
        groups[pair].append(np.stack([values[k] for k in cells]))
    assert len(groups) == 11
    effects = np.array([np.mean(groups[k],axis=0) for k in sorted(groups)])
    rng = np.random.default_rng(SEED)
    bootstrap = effects[rng.integers(11,size=(5000,11))].mean(axis=1)
    summary = dict(n=len(records), cell_scores={}, contrasts={})
    for k, val in zip(cells,effects.mean(axis=0),strict=True):
        summary["cell_scores"]["/".join(k)] = dict(zip(FIELDS,val))
    if len(cells) == 4:
        summary["paired_name_transitions"] = {}
        for mode in ("text", "sound"):
            counts = Counter(
                f"{int(row['direct', 'original', mode][0])}->{int(row['conditional', 'original', mode][0])}"
                for row in records.values()
            )
            summary["paired_name_transitions"][mode] = dict(sorted(counts.items()))
    contrasts = [("conditional","direct","original")] if len(cells)==4 else [
        (a,b,p) for a,b in [("single_column","full_table"),("sentence","single_column")]
        for p in ("target_first","rules_first")]
    for a,b,p in contrasts:
        diffs = {}
        for m in ("text","sound"):
            first,second = [cells.index((name,p,m)) for name in (a,b)]
            d = effects[:,first] - effects[:,second]
            ci = np.quantile(bootstrap[:,first] - bootstrap[:,second],[.025,.975],axis=0)
            diffs[m] = d
            summary["contrasts"][f"{a}-{b}/{p}/{m}"] = dict(
                mean=dict(zip(FIELDS,d.mean(axis=0))), ci=dict(zip(FIELDS,ci.T.tolist())))
        delta = diffs["sound"] - diffs["text"]
        ix = rng.integers(11,size=(5000,11))
        summary["contrasts"][f"{a}-{b}/{p}/gap_reduction"] = dict(
            mean=dict(zip(FIELDS,delta.mean(axis=0))),
            ci=dict(zip(FIELDS,np.quantile(delta[ix].mean(axis=1),[.025,.975],axis=0).T.tolist())))
    if len(cells)>4:
        for a in ("full_table","single_column","sentence"):
            for m in ("text","sound"):
                first,second = [cells.index((a,p,m)) for p in ("rules_first","target_first")]
                d = effects[:,first] - effects[:,second]
                ci = np.quantile(bootstrap[:,first] - bootstrap[:,second],[.025,.975],axis=0)
                summary["contrasts"][f"{a}/rules_first-target_first/{m}"] = dict(
                    mean=dict(zip(FIELDS,d.mean(axis=0))), ci=dict(zip(FIELDS,ci.T.tolist())))
    return summary


def run(folder, model):
    summary = summarize(folder, model)
    (folder/f"results_{model}.json").write_text(json.dumps(summary,indent=2)+"\n")
    for k, vals in summary["cell_scores"].items():
        print(k, " ".join(f"{f}={vals[f]:.3f}" for f in FIELDS))
    return summary


if __name__=="__main__":
    run(HERE, "audio")
