"""Evaluate rule selectivity against two nondefault alternatives."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

LETTERS = "ABCD"


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    keys = [(r["speaker"],r["clip"],r["reversed"],r["condition"],r["mapping"]) for r in rows]
    assert len(keys)==len(set(keys)) and all(len(r["logits"])==4 for r in rows)
    return rows


def balanced(row):
    return all(a != b for a,b in zip(row["mapping"],LETTERS))


def key(row):
    return row["speaker"],row["clip"],row["reversed"]


def score(row):
    indices = [n for n,c in enumerate(LETTERS) if c != row["default"]]
    z = np.array(row["logits"])[indices]
    truth = indices.index(LETTERS.index(row["correct"]))
    winners = z == z.max()
    return z[truth]-np.mean(np.delete(z,truth)), winners[truth]/winners.sum()


def interval(groups):
    means = np.asarray([np.mean(values,axis=0) for values in groups.values()])
    rng = np.random.default_rng(2481214)
    boot = means[rng.integers(len(means),size=(5000,len(means)))].mean(axis=1)
    return means.mean(axis=0).tolist(), np.quantile(boot,[.025,.975],axis=0).T.tolist()


def summary(rows):
    data = [r for r in rows if balanced(r)]
    matched = defaultdict(list)
    by_speaker = defaultdict(list)
    for row in data:
        matched[key(row)].append(row)
        by_speaker[row["speaker"]].append(score(row))
    assert all(len(block)==9 and len({r["mapping"] for r in block})==9 and
               sorted([sum(r["correct"]==label for r in block) for label in LETTERS])==[0,3,3,3]
               for block in matched.values())
    assert all(len(block)==72 for block in by_speaker.values())
    sustained = [r for group in matched.values() if all(r["top"]==r["default"] for r in group) for r in group]
    means, bounds = interval(by_speaker)
    return dict(
        n=len(data), speakers=len(by_speaker), target_logit_advantage=means[0], advantage_ci=bounds[0],
        target_top_nondefault=means[1], top_nondefault_ci=bounds[1],
        native_correct=sum(r["top"]==r["correct"] for r in data),
        native_default=sum(r["top"]==r["default"] for r in data),
        abcd_native_correct=sum(r["top"]==r["correct"] for r in rows if r["mapping"]==LETTERS),
        abcd_n=sum(r["mapping"]==LETTERS for r in rows),
        always_default_n=len(sustained),
        always_default_mean=np.mean([score(r)[0] for r in sustained]).item() if sustained else None,
        always_default_top=np.mean([score(r)[1] for r in sustained]).item() if sustained else None,
        overall_correct=sum(r["top"]==r["correct"] for r in rows), overall_n=len(rows))


def summarize(files):
    results = {}
    for path in files:
        data = read(path)
        result = {}
        for condition in sorted({r["condition"] for r in data}):
            result[condition] = summary([r for r in data if r["condition"] == condition])
        results[str(path.parent)] = result
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    print(json.dumps(summarize(p.parse_args().files),indent=2))
