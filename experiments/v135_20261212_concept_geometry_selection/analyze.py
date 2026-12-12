"""Score held-out clips against concept directions estimated from other sources."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v131_*"))))
from analyze import V081, V126, compare, load_outcomes, pair_indices
from cohort import load, recognition


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def project(features, layer, source, eligible, category, distractors, ids, categories):
    out = {}
    centers = {}
    sound = features["sound"]
    names = [s.rsplit("_", 1)[0] for s in sound["ids"]]
    sound_vectors = unit(sound[layer])
    index = {name: i for i, name in enumerate(names)}
    assert names == sorted(source)
    train = np.asarray([k in eligible for k in names])
    gold = np.asarray([source[k] for k in names])
    for mode, data in features.items():
        assert [s.rsplit("_", 1)[0] for s in data["ids"]] == names
        vectors = unit(data[layer])
        centers[mode] = {c: vectors[(gold == c) & train].mean(axis=0) for c in categories}
    for mode in centers:
        out[mode + "_typicality"] = []
        if mode != "sound":
            out[mode + "_alignment"] = []
    for k, c in zip(ids, category, strict=True):
        vector = sound_vectors[index[k]]
        d = distractors[c]
        for mode, avg in centers.items():
            out[mode + "_typicality"].append(float(vector @ unit(avg[c] - avg[d])))
            if mode != "sound":
                out[mode + "_alignment"].append(float(vector @ unit(avg[c] - centers["sound"][c])))
    return {f"{layer}/{k}": np.asarray(v) for k, v in out.items()}


def main(prospective):
    operations, pooled, rescue, _ = load_outcomes(prospective)
    raw = (V081 / "manifest.json").read_bytes()
    all_rows = json.loads(raw)
    source = {r["id"]: r["category"] for r in all_rows}
    pairs, concepts, ids, rec = [], [], [], []
    distractors = {}
    high = []
    for block, items in load(V126, "omni"):
        for e, t in enumerate(block["targets"]):
            pairs.append(block["pair"])
            concepts.append(t["category"])
            ids.append(t["id"])
            distractors[t["category"]] = block["targets"][1-e]["category"]
            margins = recognition(items, e)
            rec.append(np.mean([margins["sound", i] for i in (0, 1)]))
            high.append(min(margins["sound", i] for i in (0, 1)) >= np.log(9))
    exclude = {r["source"] for r in all_rows if r["id"] in ids}
    eligible = {r["id"] for r in all_rows if r["source"] not in exclude}
    paths = {m: V081 / f"features_{m}.npz" for m in ("sound","text","tts")}
    features = {m: np.load(f) for m, f in paths.items()}
    result = {"input_hashes": {f.name: sha256(f.read_bytes()).hexdigest() for f in paths.values()},
              "n_reference": len(eligible), "operations": {}}
    categories = set(concepts)
    scores = {"recognition": np.asarray(rec)}
    for layer in ("entrance", "final_content"):
        scores.update(project(features, layer, source, eligible, concepts, distractors, ids, categories))
    group = np.asarray(pairs)
    i, j = pair_indices(np.asarray(concepts))
    tight = np.asarray(high)[i] & np.asarray(high)[j]
    for op in operations:
        b = np.array([np.mean(pooled[k, 1, op]) for k in ids])
        r = np.array([np.mean(q) if (q := rescue[k, 1, op]) else np.nan for k in ids])
        result["operations"][op] = {
            "all": {k: compare(v, b, r, i, j, group) for k, v in scores.items()},
            "high": {k: compare(v, b, r, i[tight], j[tight], group) for k,v in scores.items()}}
        print(op, {k: round(v["pairwise"], 3) for k,v in result["operations"][op]["all"].items()})
    path = HERE / ("prospective.json" if prospective else "retrospective.json")
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] == "prospective")
