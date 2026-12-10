"""Compare both row orders on the same points, targets and passing question cells."""
from pathlib import Path
import sys
import json

import numpy as np
HERE = Path(__file__).resolve().parent
PREV = next(HERE.parent.glob("v060_*"))
sys.path.insert(0, str(PREV))
from score import PAIRS, read, digest, logits, corrected


def summarize(records, field):
    totals = np.zeros((2, 2, 3))
    weights = np.zeros(2)
    animal_scores = {}
    for pair in PAIRS:
        for a in pair:
            sums = np.zeros_like(totals)
            counts = np.zeros_like(weights)
            for r in records:
                if r["animal"] != a:
                    continue
                v = np.array(r[field])   # order, lexicon, style, modality
                gap = v[..., 1:] - v[..., :1]
                v = np.concatenate((v, gap), axis=-1)
                gate = np.array(r["gate"])
                sums += (v*gate[None, :, :, None]).sum(axis=1)
                counts += gate.sum(axis=0)
            assert counts.sum() > 0
            animal_scores[a] = (sums.sum(axis=1)/counts.sum()).tolist()
            totals += sums
            weights += counts
    per_pair = {}
    for p, q in PAIRS:
        left, right = map(np.array, (animal_scores[p], animal_scores[q]))
        per_pair[f"{p}/{q}"] = ((left[0]-left[1]+right[1]-right[0])/2).tolist()
    effect = np.mean(list(per_pair.values()), axis=0)
    balanced = totals.sum(axis=(0, 1))/(2*weights.sum())
    by_style = totals.mean(axis=0)/weights[:, None]
    return dict(observations_per_order=int(weights.sum()), by_animal_original_reversed=animal_scores,
                by_order=(totals.sum(axis=1)/weights.sum()).tolist(), balanced=balanced.tolist(),
                balanced_by_style=by_style.tolist(), first_minus_second_by_pair=per_pair,
                first_minus_second_mean=effect.tolist(),
                order_criterion=bool(all(x[2]>0 for x in per_pair.values()) and effect[2]>=.10),
                gap_criterion=bool(balanced[2]>=.10 and min(by_style[:, 2])>0))


def main():
    previous = read(PREV/"summary.json")
    rows = []
    masks = {}
    hashes = {}
    paths = [PREV/"summary.json", PREV/"score.py", HERE/"analyze.py", HERE/"protocol.md"]
    for g, pair in enumerate(PAIRS):
        folder = HERE/f"shard{g%2}"
        paths += [folder/"complete.json", folder/"queries.json", folder/"runtime.json"]
        index = read(folder/"complete.json")["hashes"]
        assert len(index)==108
        def fetch(name):
            path = folder/(name+".json")
            assert digest(path)==index[path.name]
            return logits(read(path))
        blank = np.mean([fetch(f"blank_{g}_{i}") for i in range(2)], axis=0)
        named = [corrected(fetch(f"control_{a}_{i}"), blank, b)[0] for b, a in enumerate(pair) for i in (0,1)]
        mask = np.min(named, axis=0)==1
        original = np.array(previous["controls"]["/".join(pair)]["gate"])
        common = mask & original
        masks["/".join(pair)] = dict(reversed_named_hits=np.sum(named, axis=0).tolist(),
                                     reversed=mask.tolist(), common=common.tolist())
        for r in previous["rows"]:
            a, k = r["animal"], r["item"]
            if a not in pair:
                continue
            score, raw = [], []
            for m in ("sound", "text"):
                val, single, _ = corrected(fetch(f"{a}_{k}_{m}"), blank, pair.index(a))
                score.append(np.stack((r[m], val)))
                raw.append(np.stack((r[m+"_raw"], single)))
            rows.append(dict(animal=a, item=k, matched=r["matched"], gate=common.tolist(),
                             scores=np.stack(score, axis=-1).tolist(), raw=np.stack(raw, axis=-1).tolist()))
    for p in paths:
        hashes[str(p.relative_to(HERE.parent))] = digest(p)
    chosen = [r for r in rows if r["matched"]]
    assert len(chosen)==81 and len(rows)==96
    report = dict(seed=20261210, numpy=np.__version__, hashes=hashes, controls=masks, matched=summarize(chosen,"scores"),
                  all=summarize(rows,"scores"), matched_raw=summarize(chosen,"raw"), rows=rows)
    with (HERE/"summary.json").open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("hashes","rows")}, indent=1))

if __name__=="__main__":
    main()
