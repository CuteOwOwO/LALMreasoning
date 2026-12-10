"""Test within-species ranking on wholly held-out species and rule programs."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
import sklearn

HERE = Path(__file__).resolve().parent
PARENTS = HERE.parent
PAIRS = (("dog", "cow"), ("cat", "sheep"), ("crow", "hen"), ("frog", "pig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiment(prefix):
    return next(PARENTS.glob(prefix + "_*"))


def load():
    features = experiment("v006") / "features_index.jsonl"
    native = experiment("v046")
    predicted = experiment("v051") / "summary.json"
    index = {r["sample_id"]: r for r in map(json.loads, features.read_text().splitlines())}
    check = json.loads((native / "complete.json").read_text())["records"]
    rules = json.loads(predicted.read_text())
    assert rules["gate"][1][2]
    rows = []
    for item in rules["rows"]:
        if item["mode"] != "sound":
            continue
        identity = item["id"]
        animal = item["a"]
        group, pair = next((i, p) for i, p in enumerate(PAIRS) if animal in p)
        record = native / "records" / (identity + ".json")
        assert sha(record) == check[record.name]
        answers = json.loads(record.read_text())["answers"]
        feats = index[identity]
        source = Path(feats["feature_path"])
        assert sha(source) == feats["feature_sha256"]
        raw = np.load(source)[31, 0].astype(float)
        label = pair.index(animal)
        recs = [answers[f"rec{i}"] for i in range(2)]
        recognized = all(r["selected"][label] >= .75 for r in recs)
        baseline = [np.log1p(feats["audio_seconds"])]
        for r in recs:
            baseline.extend((r["logits"][label] - r["logits"][1-label], r["full"][label]))
        choices = np.asarray(item["value"])[:, 1, 2]
        rows.append((identity, animal, group, recognized, baseline, raw / np.linalg.norm(raw), choices))
    assert len(rows) == 96
    paths = [features, native / "complete.json", predicted, Path(__file__), HERE / "protocol.md"]
    return rows, {str(p): sha(p) for p in paths}


def rms(x):
    return max(float(np.sqrt(np.mean(np.sum(x**2, axis=1)))), 1e-12)


def rank_outcomes(p, y):
    success, failure = p[y == 1], p[y == 0]
    diff = success[:, None] - failure
    points = np.sum(diff > 0) + .5 * np.sum(diff == 0)
    return float(points), int(diff.size)


def evaluate(data):
    animals = np.array([r[1] for r in data])
    group = np.array([r[2] for r in data])
    baseline = np.stack([r[4] for r in data])
    hidden = np.stack([r[5] for r in data])
    y = np.stack([r[6] for r in data])
    folds = []
    for g, program in itertools.product(range(4), range(3)):
        train = group != g
        test = group == g
        other = [i for i in range(3) if i != program]
        # Training transformations use only the other six animal classes.
        sd = baseline[train].std(axis=0).clip(1e-6)
        b_fit, h_fit, y_fit = [], [], []
        for a in sorted(set(animals[train])):
            select = animals == a
            sub = baseline[select] / sd
            latent = hidden[select]
            b_fit.append(sub - sub.mean(axis=0))
            h_fit.append(latent - latent.mean(axis=0))
            sub_y = y[select][:, other].mean(axis=1)
            y_fit.append(sub_y - sub_y.mean())
        b_fit, h_fit, y_fit = map(np.concatenate, (b_fit, h_fit, y_fit))
        b_scale, h_scale = rms(b_fit), rms(h_fit)
        x_train = b_fit / b_scale
        x_test = baseline[test] / (sd * b_scale)
        full_train = np.c_[x_train, h_fit / h_scale]
        full_test = np.c_[x_test, hidden[test] / h_scale]
        scores = {
            "confidence_duration": Ridge(alpha=10).fit(x_train, y_fit).predict(x_test),
            "with_geometry": Ridge(alpha=10).fit(full_train, y_fit).predict(full_test),
            "other_rule_outcomes": y[test][:, other].mean(axis=1),
        }
        by_animal = {}
        for a in sorted(set(animals[test])):
            mask = animals[test] == a
            by_animal[a] = {k: rank_outcomes(p[mask], y[test, program][mask]) for k, p in scores.items()}
        total = {k: [sum(v[k][i] for v in by_animal.values()) for i in range(2)] for k in scores}
        folds.append(dict(group=g, held_rule=program, counts=total, by_animal=by_animal))
    metrics = {}
    for key in scores:
        hits = sum(r["counts"][key][0] for r in folds)
        comparisons = sum(r["counts"][key][1] for r in folds)
        metrics[key] = hits / comparisons if comparisons else None
    wins = sum(r["counts"]["with_geometry"][0] > r["counts"]["confidence_duration"][0] for r in folds)
    return dict(n=len(data), outcomes=len(data)*3, scores=metrics, comparisons=comparisons,
                geometry_folds_won=wins, folds=folds)


def main():
    rows, hashes = load()
    model = json.loads((experiment("v006")/"config.json").read_text())["model"]
    result = dict(model=model, hashes=hashes, numpy=np.__version__, sklearn=sklearn.__version__,
                  recognized=evaluate([r for r in rows if r[3]]), all=evaluate(rows))
    for name in ("recognized", "all"):
        print(name, {key: val for key, val in result[name].items() if key != "folds"})
    with (HERE / "summary.json").open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
