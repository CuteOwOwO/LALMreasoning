"""Predict environmental-sound four-name distributions using frozen diagnostics."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def probs(logits):
    values = np.exp(np.asarray(logits) - np.max(logits))
    return values / values.sum()


def tv(pred, target):
    return abs(pred - target).sum(axis=-1) / 2


def load(folder, pattern):
    manifest = (folder / "manifest.json").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    rows = []
    for block in json.loads(manifest)["blocks"]:
        results = json.loads((folder / pattern.format(block["id"])).read_bytes())
        assert results["manifest"] == digest
        rec, answers = {}, {}
        for j, r in zip(block["jobs"], results["rows"], strict=True):
            dist = probs(r["logits"])
            e, mode = j["event"], j["mode"]
            if j["task"] == "recognition":
                if mode == "sound":
                    rec[e, j["reverse"]] = dist[::-1] if j["reverse"] else dist
            else:
                layout = j["row_order"], j["col_order"], j["shift"]
                answers[layout, mode, e] = dist
        for layout, mode, e in answers:
            if mode != "sound":
                continue
            p = (rec[e, 0] + rec[e, 1]) / 2
            kernels = np.stack([answers[layout, "text", i] for i in (0, 1)])
            rows.append((block["pair"], 2 * e + layout[-1], answers[layout, mode, e],
                         answers[layout, "silence", 0], p @ kernels, kernels.mean(axis=0)))
    return [np.asarray(col) for col in zip(*rows)], digest


def analyze(folder, pattern):
    (pair, gold, target, quiet, named, uniform), digest = load(folder, pattern)
    assert len(target) == 1760 and len(set(pair)) == 11
    predictions = dict(silence=quiet, recognition=named, uniform=uniform)
    weights = {}
    for label, base in [("recognition_mix", named), ("uniform_mix", uniform)]:
        pred = np.empty_like(base)
        weights[label] = {}
        for held in np.unique(pair):
            test = pair == held
            grid = np.linspace(0, 1, 101)
            losses = [tv(w * base[~test] + (1-w) * quiet[~test], target[~test]).mean() for w in grid]
            w = grid[np.argmin(losses)]
            pred[test] = w * base[test] + (1-w) * quiet[test]
            weights[label][str(held)] = float(w)
        predictions[label] = pred
    metrics = {}
    for label, pred in predictions.items():
        unique_target = (target == target.max(axis=1, keepdims=True)).sum(axis=1) == 1
        unique_pred = (pred == pred.max(axis=1, keepdims=True)).sum(axis=1) == 1
        agree = (pred.argmax(axis=1) == target.argmax(axis=1)) & unique_pred
        wrong = unique_target & (target.argmax(axis=1) != gold)
        metrics[label] = dict(mean_tv=float(tv(pred, target).mean()),
                              top_agreement=float(agree[unique_target].mean()),
                              wrong_name_agreement=float(agree[wrong].mean()),
                              unique_targets=int(unique_target.sum()), wrong_targets=int(wrong.sum()))
    delta = tv(predictions["uniform_mix"], target) - tv(predictions["recognition_mix"], target)
    return dict(manifest_sha256=digest, n=len(pair), metrics=metrics, weights=weights,
                tv_gain_by_pair={str(p): float(delta[pair == p].mean()) for p in np.unique(pair)})


if __name__ == "__main__":
    summary = {}
    for version, pattern in [("v121", "block_{:03}.json"), ("v126", "omni_block_{:03}.json")]:
        summary[version] = analyze(next(HERE.parent.glob(version + "_*")), pattern)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    for version, data in summary.items():
        print(version, data["metrics"], data["tv_gain_by_pair"])
