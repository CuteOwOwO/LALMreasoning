"""Independent evidence scale, additivity, and route orientation."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def report(rows):
    y = np.array([r["logits"][0] - r["logits"][1] for r in rows])
    baseline = np.array([r["baseline"] for r in rows])
    a = np.array([r["first"] for r in rows]) - baseline
    b = np.array([r["second"] for r in rows]) - baseline
    predicted = np.array([r["prediction"] for r in rows])
    assert np.allclose(predicted, baseline + a + b)
    strong = baseline + np.where(np.abs(a) > np.abs(b), a, b)
    error = predicted-y
    other = strong-y
    rms = lambda e: float(np.sqrt(np.mean(e**2)))
    ratio = np.minimum(np.abs(a),np.abs(b))/np.maximum(np.maximum(np.abs(a),np.abs(b)),1e-9)
    big = (np.abs(a)>=.5)&(np.abs(b)>=.5)&(ratio>=.5)&(a*b<0)
    source = np.array([r["source"] for r in rows])
    pairwise = np.array([np.mean((error**2-other**2)[source == s]) for s in np.unique(source)])
    draws = np.random.default_rng(2441214).integers(len(pairwise), size=(5000,len(pairwise)))
    ci = np.quantile(pairwise[draws].mean(axis=1), [.025,.975]).tolist()
    return dict(n=len(rows), add_rmse=rms(error), single_rmse=rms(other), delta_mse_ci=ci,
                first_rms=rms(a), second_rms=rms(b), interaction_mean=float(error.mean()),
                sign_accuracy=int(np.sum((predicted>0)==(y>0))), high_balanced_opposing=int(big.sum()),
                high_balanced_add_rmse=rms(error[big]) if big.any() else None,
                high_balanced_single_rmse=rms(other[big]) if big.any() else None,
                joint_l2_median=float(np.median(np.linalg.norm([r["activation_l2"] for r in rows], axis=1))))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    folder=ap.parse_args().folder
    group=defaultdict(list)
    for file in sorted(folder.glob("*_joint.jsonl")):
        for r in read(file):
            if r["settings"][0][0] != r["settings"][1][0]:
                group[r["layout"]].append(r)
    stats={}
    for layout, rows in group.items():
        stats[layout]=report(rows)
        for mapping in (0,1):
            subset=[r for r in rows if r["mapping"]==mapping]
            stats[layout][f"mapping_{mapping}"]=report(subset)
            for limb in ("first","second"):
                selected=[]
                for r in subset:
                    position=0 if limb=="first" else 1
                    donor=r["settings"][position][0]
                    intended=int(donor=="Y")^r["candidate_order"]^mapping
                    selected.append((r[limb]-r["baseline"])*(-1)**intended)
                stats[layout][f"mapping_{mapping}"][limb+"_effect_aligned_with_rule"]=float(np.mean(selected))
        if any(r["settings"][0][1] != 1 for r in rows):
            stats[layout]["by_strength"]={f"{a}_{b}":report([r for r in rows if r["settings"][0][1]==a and r["settings"][1][1]==b])
                                         for a in (.25,.5,.75,1.) for b in (.25,.5,.75,1.)}
    (folder/"summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
