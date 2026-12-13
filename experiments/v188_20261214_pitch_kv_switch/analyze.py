"""Summarize the four-permutation score and whole-vocabulary answer transfer."""
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v182_*"))
CONDITIONS = ("X", "Y", "C")
PERMUTATIONS = tuple(itertools.product(range(2), repeat=2))
DIRECTION = np.array([1, -1, -1, 1])
BOOT_SEED = 1881214
SAMPLES = 2000


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def put(name, data):
    with (ROOT/name).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def f0():
    sources = [s for s in read(PARENT/"manifest.json")["data"] if s["split"] == "test"]
    results = {}
    for cond, high, low in (("X","hl","ll"), ("C","hh","lh")):
        f0s = [(s["clips"][high]["f0"], s["clips"][low]["f0"]) for s in sources]
        gaps = [float(1200*np.log2(a/b)) for a,b in f0s if a is not None and b is not None]
        results[cond] = dict(n_sources=len(sources), observed_paired_f0=len(gaps),
                             f0_order_correct=sum(x > 0 for x in gaps),
                             median_gap_cents=float(np.median(gaps)))
    for key, x, c in (("higher", "hl","hh"), ("lower","ll","lh")):
        changes = [1200*np.log2(s["clips"][c]["f0"]/s["clips"][x]["f0"])
                   for s in sources if s["clips"][x]["f0"] is not None and s["clips"][c]["f0"] is not None]
        results["C"][key+"_change"] = dict(n=len(changes), median_abs_cents=float(np.median(np.abs(changes))))
    return results


def indexed(rows, key):
    index = {key(r):r for r in rows}
    assert len(index) == len(rows)
    return index


def data_key(row):
    return (row["source"], row["order"], row["mapping"], row["donor"], row["k"])


def margins(rows):
    a = np.array([r["logits"] for r in rows], dtype=float).reshape(-1,4,2)
    return (a[:,:,0]-a[:,:,1]) @ DIRECTION / 4


def info(scores, boot):
    samples = scores[boot].mean(axis=1)
    return dict(mean=float(scores.mean()), ci=np.quantile(samples,[.025,.975]).tolist(),
                n_positive=int((scores > 0).sum()), n_negative=int((scores < 0).sum()),
                n_zero=int((scores == 0).sum()))


def clean_only():
    raw = lines(ROOT/"clean.jsonl")
    idx = indexed(raw, data_key)
    source_ids = sorted({r["source"] for r in raw})
    L, = {r["k"] for r in raw}
    keys = [(src,o,m) for src in source_ids for o,m in PERMUTATIONS]
    assert len(source_ids) == 64 and len(raw) == len(keys)*3
    boot = np.random.default_rng(BOOT_SEED).integers(0,64,(SAMPLES,64))
    scores = {
        c: margins([idx[(*key,c,L)] for key in keys])
        for c in CONDITIONS
    }
    endpoint_delta = max(
        abs(a-b)
        for src,o,m in keys
        for a,b in zip(idx[src,o,m,"Y",L]["logits"], idx[src,1-o,m,"X",L]["logits"])
    )
    assert endpoint_delta <= max(
        v["repeat"] for v in read(ROOT/"audit.json")["test"]
    ), endpoint_delta
    return scores, keys, L, idx, boot, endpoint_delta


def analyze():
    scores, keys, L, clean, boot, y_order_error = clean_only()
    count = len(keys)
    # Head token ids verified by the measurement runner.
    answers = (32,33)
    eligible = {
        key for key in keys
        if clean[(*key,"X",L)]["top"] == answers[key[1]^key[2]]
        and clean[(*key,"Y",L)]["top"] == answers[key[1]^key[2]^1]
    }
    raw = []
    max_recorded_endpoint_error = 0.
    audit = read(ROOT/"audit.json")
    for b in range(32):
        directory = ROOT/f"sweep_{b%2}"
        rows = lines(directory/f"{b:03}.jsonl")
        local = read(directory/f"{b:03}_endpoints.json")
        assert len(rows) == 8 * 2 * (L+1)
        endpoint_tolerance = max(audit["test"][b]["repeat"], local["repeat"])
        for r in rows:
            if r["k"] not in (0,L):
                continue
            ref = clean[(r["source"],r["order"],r["mapping"],r["donor"] if r["k"]==0 else "X",L)]
            delta = max(abs(a-b) for a,b in zip(r["logits"],ref["logits"],strict=True))
            assert delta <= endpoint_tolerance and r["top"] == ref["top"]
            max_recorded_endpoint_error = max(delta, max_recorded_endpoint_error)
        raw.extend(rows)
    idx = indexed(raw, data_key)
    del raw
    x = info(scores["X"], boot)
    clean_stats = {c: info(scores[c], boot) for c in CONDITIONS}
    for c in CONDITIONS:
        rows = [clean[(*key,c,L)] for key in keys]
        clean_stats[c]["full_top_correct"] = int(sum(r["top"] == answers[r["order"]^r["mapping"]^(c=="Y")]
                                                     for r in rows))
    layers = []
    for k in range(L+1):
        ys = [idx[(*key,"Y",k)] for key in keys]
        cs = [idx[(*key,"C",k)] for key in keys]
        y_score, c_score = margins(ys), margins(cs)
        if k in (0,L):
            assert np.array_equal(y_score, -scores["X"] if k == 0 else scores["X"])
            assert np.array_equal(c_score, scores["C"] if k == 0 else scores["X"])
        row = dict(k=k, Y=info(y_score,boot), C=info(c_score,boot), X=x,
                   Y_minus_C=info(y_score-c_score,boot))
        row["flip"] = {}
        for label, cases in (("Y",ys), ("C",cs)):
            row["flip"][label] = dict(
                switched=sum(r["top"] == clean[(*key,"Y",L)]["top"]
                             for key,r in zip(keys,cases) if key in eligible),
                stays_X=sum(r["top"] == clean[(*key,"X",L)]["top"]
                            for key,r in zip(keys,cases) if key in eligible),
                denominator=len(eligible), total_permutations=count)
        layers.append(row)
    put("summary.json", dict(model_layers=L, source_count=64, rows=len(idx), acoustics=f0(), clean=clean_stats,
                            bootstrap_resamples=SAMPLES, bootstrap_seed=BOOT_SEED,
                            endpoint_max_observed_error=max_recorded_endpoint_error,
                            clean_reverse_logit_error=y_order_error, layers=layers))
    with (ROOT/"curve.csv").open("x") as f:
        csvout = csv.writer(f, lineterminator="\n")
        csvout.writerow(["k",*[f"{c}_{col}" for c in ("Y","C","X") for col in ("mean","ci_low","ci_high")],
                         "Y_switches","C_switches","eligible","total_permutations"])
        for row in layers:
            csvout.writerow([row["k"],*[value for c in ("Y","C","X") for value in (row[c]["mean"],*row[c]["ci"])],
                             row["flip"]["Y"]["switched"], row["flip"]["C"]["switched"], len(eligible), count])


if __name__ == "__main__":
    if sys.argv[1:] == ["acoustics"]:
        print(json.dumps(f0(),indent=2))
    elif sys.argv[1:] == ["clean"]:
        scores, keys, L, idx, boot, error = clean_only()
        print(json.dumps(dict(clean={k: info(s, boot) for k,s in scores.items()},
                              y_reverse_error=error, f0=f0()), indent=2))
    else:
        assert not sys.argv[1:]
        analyze()
