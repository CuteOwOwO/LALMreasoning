"""Descriptive direction and crossing checks on the already sealed factor grid."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def key(x):
    return tuple(x[k] for k in ("source", "order", "mapping", "q", "m"))


def letter(d):
    if d == 0:
        return -1
    return 32 if d > 0 else 33


def clean_metrics(rows):
    by_level = defaultdict(list)
    for row in rows:
        by_level[row["level"]].append(row)
    result = {}
    for level, subset in sorted(by_level.items()):
        margins = defaultdict(list)
        top_correct = 0
        for row in subset:
            direction = (-1) ** (row["order"] + row["mapping"])
            margins[row["source"]].append(direction * row["d"])
            top_correct += row["top"] == letter(direction * level)
        assert all(len(values) == 4 for values in margins.values())
        scores = np.array([np.mean(values) for values in margins.values()])
        result[level] = dict(
            mean_signed_score=float(scores.mean()),
            n_sources=len(scores),
            correct_source_directions=int(np.sum(scores * level > 0)) if level else None,
            correct_tops=int(top_correct) if level else None,
            n_trials=len(subset),
            non_ab_tops=sum(row["top"] not in (32, 33) for row in subset),
        )
    return result


def paired_choice_gain(by_source):
    counts = np.array([(sum(outcomes), len(outcomes)) for outcomes in by_source.values()])
    if not len(counts):
        return None
    boot = np.random.default_rng(2091214).integers(len(counts), size=(2000, len(counts)))
    sampled = counts[boot].sum(axis=1)
    difference, trials = counts.sum(axis=0)
    return dict(gain=float(difference / trials),
                ci=np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975]).tolist(),
                sources=len(counts), n=int(trials))


def main():
    seal = json.loads((ROOT/"seal.json").read_text())
    assert hashlib.sha256((ROOT/"predictions.jsonl").read_bytes()).hexdigest() == seal["predictions_sha"]
    pred = {key(r):r for r in read_lines(ROOT/"predictions.jsonl")}
    actual = {key(r):r for p in sorted((ROOT/"joint").glob("*.jsonl")) for r in read_lines(p)}
    assert pred.keys() == actual.keys()
    disagreement = {"n":0, "additive_right":0, "dominant_right":0}
    by_source = defaultdict(list)
    choice_gains = {k: defaultdict(list) for k in ("all", "near_boundary", "disagree")}
    for k,r in pred.items():
        src,o,m,a,b=k
        if a*b>=0:
            continue
        real = actual[k]
        P, B = letter(r["pred"]),letter(r["stronger"])
        gain = int(P == real["top"]) - int(B == real["top"])
        choice_gains["all"][src].append(gain)
        if abs(r["pred"]) <= 0.05:
            choice_gains["near_boundary"][src].append(gain)
        if P != B:
            choice_gains["disagree"][src].append(gain)
            disagreement["n"]+=1
            disagreement["additive_right"]+=int(P == real["top"])
            disagreement["dominant_right"]+=int(B == real["top"])
        by_source[src,a,b].append(tuple(float(x*(-1)**(o+m)) for x in
                                (r["pred"],real["d"],r["stronger"],r["q_only"],r["m_only"])))
    s={k:np.mean(v,axis=0) for k,v in by_source.items()}
    assert all(len(rows)==4 for rows in by_source.values())
    sources=sorted({k[0] for k in s})
    records=[]
    for varying in ("Q", "M"):
        for src in sources:
            for fixed in (-500,-250,250,500):
                dir_=1 if fixed>0 else -1
                cases = ((src,-250*dir_,fixed),(src,-500*dir_,fixed)) if varying=="Q" else (
                         (src,fixed,-250*dir_),(src,fixed,-500*dir_))
                low,high = [s[k]*dir_ for k in cases]
                cross=(low>0)&(high<0)
                records.append(dict(source=src,varying=varying,fixed=fixed,
                              weak=low.tolist(),strong=high.tolist(),
                              crossing_pred=bool(cross[0]),crossing_actual=bool(cross[1]),
                              crossing_stronger=bool(cross[2])))
    metrics={}
    for label in ("Q","M","both"):
        take=[v for v in records if label=="both" or v["varying"]==label]
        actual_n=sum(r["crossing_actual"] for r in take)
        for method in ("pred","stronger"):
            hit=sum(r["crossing_actual"] and r["crossing_"+method] for r in take)
            m=sum(r["crossing_"+method] for r in take)
            metrics.setdefault(label,dict(n=len(take),real_crossings=actual_n,methods={}))
            metrics[label]["methods"][method]=dict(predicted_crossings=m,correct_crossings=hit,
                                                   false_crossings=m-hit,missed_crossings=actual_n-hit)
        metrics[label]["stronger_opposition_moves_actual"]=int(sum(r["strong"][1]<r["weak"][1] for r in take))
    summary = dict(disagreement=disagreement, dose=metrics,
                   choice_gain={k: paired_choice_gain(v) for k, v in choice_gains.items()},
                   clean=clean_metrics(read_lines(ROOT / "clean.jsonl")))
    with (ROOT/"dose_checks.json").open("x") as f:
        json.dump(dict(summary, records=records),f,indent=2)
        f.write("\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
