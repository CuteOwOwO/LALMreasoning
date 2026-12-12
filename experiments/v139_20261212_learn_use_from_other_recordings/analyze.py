"""Fit probe-free audio selection using only a disjoint recording bank."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v133_*"))))
# Load the v133 diagnostic by path because the versioned modules share a file name.
from runpy import run_path
helper = run_path(str(next(HERE.parent.glob("v133_*/analyze.py"))))
diagnostic = helper["diagnostic"]
V081, V126 = helper["V081"], helper["V126"]
centered, compare, load_outcomes, pair_indices = (helper[k] for k in
    ("centered", "compare", "load_outcomes", "pair_indices"))
from cohort import load


def kernel_fit(train, target, test, reg=.5):
    return test @ train.T @ np.linalg.solve(train @ train.T + reg * np.eye(len(train)), target)


def main(prospective):
    operations, pooled, rescue, _ = load_outcomes(prospective)
    sound = np.load(V081 / "features_sound.npz")
    acoustic = json.loads((V081 / "acoustic_style_features.json").read_text())
    targets = {t["id"]: (t["source"], b["pair"]) for b, _ in load(V126, "omni") for t in b["targets"]}
    used_sources = {t[0] for t in targets.values()}
    rows = {}
    provenance = {}
    for f in sorted(V081.glob("shard*/*_sound.json")):
        raw = f.read_bytes()
        item = json.loads(raw)
        k = item["id"]
        assert k not in rows
        rows[k] = item
        provenance[k] = sha256(raw).hexdigest()
    ids = [k.rsplit("_",1)[0] for k in sound["ids"]]
    concepts = np.asarray([rows[k]["category"] for k in ids])
    held = np.asarray([k in targets for k in ids])
    train = np.asarray([str(rows[k]["source"]) not in used_sources and k not in targets for k in ids])
    assert int(held.sum()) == 220 and int(train.sum()) <= 780
    base, emb = [], []
    responses = []
    for k in ids:
        rec, use = diagnostic(rows[k])
        base.append([*rec, *acoustic[k + "_sound"][1:5]])
        responses.append(np.mean(use))
    base = np.asarray(base)
    for layer in ("entrance", "spread", "final_content"):
        emb.append(np.asarray(sound[layer], dtype=float))
    def measured_features(x):
        train_x = centered(x[train], concepts[train])
        held_x = centered(x[held], concepts[held])
        if x.shape[1] < 10:
            dim_scale = np.maximum(train_x.std(axis=0), 1e-12)
            train_x, held_x = train_x / dim_scale, held_x / dim_scale
        scale = max(np.sqrt(np.square(train_x).sum(axis=1).mean()), 1e-12)
        return train_x/scale, held_x/scale
    response = centered(np.asarray(responses)[train], concepts[train])
    base_train, base_held = measured_features(base)
    emb_train, emb_held = [np.concatenate(xs, axis=1) for xs in zip(*map(measured_features, emb))]
    base_train_predict = kernel_fit(base_train, response, base_train)
    base_held_predict = kernel_fit(base_train, response, base_held)
    predictors = {
        "recognition": np.asarray(base)[held, :2].mean(axis=1),
        "acoustic_recognition": base_held_predict,
        "embedding": kernel_fit(emb_train, response, emb_held),
        "base_plus_embedding": kernel_fit(np.column_stack([base_train, emb_train]), response,
                                           np.column_stack([base_held, emb_held])),
        "embedding_residual": base_held_predict + kernel_fit(emb_train, response-base_train_predict, emb_held),
    }
    held_ids = np.asarray(ids)[held]
    pairs = np.asarray([targets[k][1] for k in held_ids])
    high = (np.asarray(base)[held,:2].min(axis=1) >= np.log(9))
    i, j = pair_indices(concepts[held])
    tight = high[i] & high[j]
    outcome = {}
    for op in operations:
        observed = np.array([np.mean(pooled[k, 1, op]) for k in held_ids])
        r = np.array([np.mean(q) if (q := rescue[k, 1, op]) else np.nan for k in held_ids])
        outcome[op] = {
            "all": {name: compare(v, observed, r, i, j, pairs) for name,v in predictors.items()},
            "high": {name: compare(v, observed, r, i[tight], j[tight], pairs) for name,v in predictors.items()},
        }
        print(op, {name:round(s["pairwise"],3) for name,s in outcome[op]["all"].items()})
    report = dict(n_train=int(train.sum()), n_test=int(held.sum()), outcomes=outcome, input_hashes=provenance)
    out = HERE / ("prospective.json" if prospective else "retrospective.json")
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] == "prospective")
