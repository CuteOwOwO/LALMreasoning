"""Select coordinate signs without access to QA responses."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent / "v006_20261209_trimodal_geometry"
SEED = 20261209
MODES = ("sound", "tts")
CONDITIONS = ("identity", "target", "sham")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    assert np.all(norms > 0)
    return matrix / norms


def select(source, reference, indices):
    audio = unit(source[indices] - source[indices].mean(0))
    text = unit(reference[indices] - reference[indices].mean(0))
    association = (audio * text).mean(0)
    target = np.argsort(association, kind="stable")[:256]
    assert association[target].max() < 0
    return target


def main():
    assert not (HERE / "geometry.json").exists()
    manifest = read_rows(V6 / "manifest.jsonl")
    features = {row["sample_id"]: row for row in read_rows(V6 / "features_index.jsonl")}
    labels = sorted({row["concept"] for row in manifest})
    x = {}
    for row in manifest:
        info = features[row["sample_id"]]
        assert sha(info["feature_path"]) == info["feature_sha256"]
        x[row["sample_id"]] = np.load(info["feature_path"], mmap_mode="r")[0, 1].astype("float64")
    train = {}
    for mode in (*MODES, "text"):
        train[mode] = np.array([[x[r["sample_id"]] for r in manifest
                                if r["split"] == "train" and r["concept"] == c and r["modality"] == mode]
                               for c in labels])
        assert train[mode].shape == (9, 24, 4096)
    ref = train["text"].mean(1)
    references = unit(ref - ref.mean(0))
    output = {"model": json.loads((V6 / "config.json").read_text())["model"],
              "python": platform.python_version(), "numpy": np.__version__, "seed": SEED,
              "hashes": {p.name: sha(p) for p in (V6/"features_index.jsonl", V6/"manifest.jsonl",
                                                   HERE/"geometry.py", HERE/"protocol.md")}, "modes": {}}
    scores = []
    for mi, mode in enumerate(MODES):
        source = train[mode].mean(1)
        all_ids = np.arange(len(labels))
        target = select(source, ref, all_ids)
        energy = (train[mode] ** 2).mean((0, 1))
        rng = np.random.default_rng(SEED + mi)
        sham = []
        for group in np.array_split(np.argsort(energy, kind="stable"), 16):
            count = len(np.intersect1d(group, target))
            sham.extend(rng.choice(np.setdiff1d(group, target), size=count, replace=False).tolist())
        masks = {"identity": [], "target": sorted(target.tolist()), "sham": sorted(sham)}
        assert len(set(sham)) == 256 and set(sham).isdisjoint(target)
        entry = {"indices": masks, "metrics": {}, "train_feature_energy_frac": {
            k: energy[v].sum() / energy.sum() for k, v in masks.items()}}
        for split in ("validation", "test"):
            rows = [r for r in manifest if r["split"] == split and r["modality"] == mode]
            label_ids = np.array([labels.index(r["concept"]) for r in rows])
            values = unit(np.stack([x[r["sample_id"]] for r in rows]) - source.mean(0))
            metrics = {}
            for key, idx in masks.items():
                changed = values.copy()
                changed[:, idx] *= -1
                logits = changed @ references.T
                correct = logits[np.arange(len(rows)), label_ids]
                margin = (9 * correct - logits.sum(1)) / 8
                metrics[key] = dict(mean_margin=margin.mean(), top1=int((logits.argmax(1) == label_ids).sum()), n=len(rows))
                for row, m in zip(rows, margin):
                    scores.append(dict(sample_id=row["sample_id"], condition=key, split=split, margin=m))
            metrics["passed"] = bool(metrics["target"]["mean_margin"] > max(metrics[k]["mean_margin"] for k in ("identity", "sham")))
            entry["metrics"][split] = metrics
        # Held-class directions use eight classes. All nine names are candidate references.
        loco = []
        for i, label in enumerate(labels):
            included = all_ids[all_ids != i]
            dims = select(source, ref, included)
            rr = unit(ref - ref[included].mean(0))
            rows = [r for r in manifest if r["split"] == "test" and r["modality"] == mode and r["concept"] == label]
            values = unit(np.stack([x[r["sample_id"]] for r in rows]) - source[included].mean(0))
            for cond, idx in [("identity", []), ("target", dims)]:
                v = values.copy()
                v[:, idx] *= -1
                sim = v @ rr.T
                loco.append(dict(concept=label, condition=cond, margin=float(((9*sim[:, i]-sim.sum(1))/8).mean())))
        entry["held_class"] = loco
        output["modes"][mode] = entry
    (HERE / "margins.jsonl").write_text("".join(json.dumps(r)+"\n" for r in scores))
    (HERE / "geometry.json").write_text(json.dumps(output, indent=2)+"\n")
    for mode, entry in output["modes"].items():
        print(mode, entry["metrics"])


if __name__ == "__main__":
    main()
