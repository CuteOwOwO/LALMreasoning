"""Predict use of a recording from a fixed, independent behavioral diagnostic."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v131_*"))))
from analyze import V081, V126, centered, compare, fit_predict, load_outcomes, pair_indices
from cohort import load, recognition


def diagnostic(source):
    answers = source["answers"]
    recognition_margins = []
    for i in (0, 1):
        p = answers[f"r{i}"]["logits"][::1-2*i]
        recognition_margins.append(float(p[0] - np.logaddexp.reduce(p[1:])))
    use = []
    for i in range(4):
        margins = [answers[f"u{i}_{inv}"]["logits"][inv] -
                   answers[f"u{i}_{inv}"]["logits"][1-inv] for inv in (0, 1)]
        use.append(np.mean(margins))
    return recognition_margins, use


def main(prospective):
    operations, pooled, rescue, _ = load_outcomes(prospective)
    inputs = {}
    for file in sorted(V081.glob("shard*/*_sound.json")):
        if file.name in inputs:
            raise ValueError(f"duplicate source output {file.name}")
        inputs[file.name] = file
    acoustic = json.loads((V081 / "acoustic_style_features.json").read_text())
    rows = []
    source_hashes = {}
    for block, data in load(V126, "omni"):
        for e, t in enumerate(block["targets"]):
            k = t["id"]
            rec = recognition(data, e)
            path = inputs[k + "_sound.json"]
            raw = path.read_bytes()
            source_hashes[k] = sha256(raw).hexdigest()
            item = json.loads(raw)
            assert item["source"] == t["source"] and item["category"] == t["category"]
            old_rec, probe = diagnostic(item)
            rows.append((block["pair"], t["category"], k, old_rec, probe,
                         [rec["sound", i] for i in (0, 1)], acoustic[k + "_sound"][1:5]))
    group, concept, ids, old_rec, probe, new_rec, audio = map(np.asarray, zip(*rows))
    strong = (new_rec.min(axis=1) >= np.log(9)) & (old_rec.min(axis=1) >= np.log(9))
    i, j = pair_indices(concept)
    tight = strong[i] & strong[j]
    rec = centered(np.column_stack([old_rec, new_rec]), concept)
    cov = centered(audio, concept)
    behavior = centered(np.column_stack([probe, probe.min(axis=1)]), concept)
    results = {}
    for op in operations:
        a, b = [np.array([np.mean(pooled[k, table, op]) for k in ids]) for table in (0, 1)]
        r = np.array([np.mean(q) if (q := rescue[k, 1, op]) else np.nan for k in ids])
        d = centered(a, concept)
        scores = {"direct_probe": probe.mean(axis=1), "minimum_probe": probe.min(axis=1),
                  "four_way_recognition": old_rec.mean(axis=1), "two_way_recognition": new_rec.mean(axis=1)}
        scores.update({k: fit_predict(group, d, fs) for k, fs in
                       {"rec_acoustics": [rec, cov], "rec_acoustics_probe": [rec, cov, behavior],
                        "probe_only": [behavior]}.items()})
        results[op] = {
            "all": {k: compare(v, b, r, i, j, group) for k,v in scores.items()},
            "strong": {k: compare(v, b, r, i[tight], j[tight], group) for k,v in scores.items()},
        }
        ri, rj = r[i], r[j]
        valid = np.isfinite(ri) & np.isfinite(rj)
        results[op]["oracle_rescue_gain"] = float(np.mean(abs(ri[valid]-rj[valid]))/2)
        results[op]["oracle_rescue_gain_strong"] = float(np.mean(abs(ri[valid & tight]-rj[valid & tight]))/2)
        results[op]["oracle_log_odds_gain"] = float(np.mean(abs(b[i]-b[j]))/2)
        print(op, "all", {k: round(v["pairwise"], 3) for k,v in results[op]["all"].items()})
        print(op, "strong", {k: round(v["pairwise"], 3) for k,v in results[op]["strong"].items()})
    path = HERE / ("prospective.json" if prospective else "retrospective.json")
    path.write_text(json.dumps(dict(operations=results, n_strong=int(strong.sum()), source_hashes=source_hashes), indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] == "prospective")
