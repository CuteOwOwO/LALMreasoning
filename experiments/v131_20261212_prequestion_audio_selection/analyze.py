"""Leave event pairs out when estimating which same-event clip to use."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load, recognition

V126 = next(HERE.parent.glob("v126_*"))
V129 = next(HERE.parent.glob("v129_*"))
V081 = next(HERE.parent.glob("v081_*"))
SEED = 1311212


def load_outcomes(prospective):
    folder = V129 if prospective else V126
    pooled = defaultdict(list)
    rescue = defaultdict(list)
    text = defaultdict(list)
    operations = ("direct", "opposite", "compose") if prospective else ("direct",)
    for block, items in load(folder, "omni"):
        quiet = {(j.get("table", 0), j["task"], j["row_order"], j["col_order"], j["shift"]):
                 np.argmax(r["logits"]) // 2
                 for j, r in items if j["mode"] == "silence"}
        for job, row in items:
            if job["task"] == "recognition" or job["mode"] not in ("sound", "text"):
                continue
            task = job["task"] if prospective else "direct"
            table = job["table"] if prospective else job["col_order"]
            index = block["targets"][job["event"]]["id"]
            event = job["gold"] // 2
            logits = row["logits"]
            value = float(np.logaddexp(*logits[2*event:2*event+2])
                          - np.logaddexp(*logits[2*(1-event):2*(1-event)+2]))
            if job["mode"] == "sound":
                pooled[index, table, task].append(value)
                key = job.get("table", 0), job["task"], job["row_order"], job["col_order"], job["shift"]
                if quiet[key] != event:
                    rescue[index, table, task].append(float(value > 0))
            else:
                text[table, task].append(value > 0)
    return operations, pooled, rescue, {f"{i}/{op}": float(np.mean(v)) for (i, op), v in text.items()}


def centered(features, groups):
    output = np.array(features, dtype=float)
    for group in np.unique(groups):
        ind = groups == group
        output[ind] -= output[ind].mean(axis=0)
    return output


def fit_predict(groups, y, feature_sets):
    pred = np.empty(len(groups))
    for group in np.unique(groups):
        test = groups == group
        xs = []
        for x in feature_sets:
            if x.shape[1] < 10:
                x = x / np.maximum(x[~test].std(axis=0), 1e-12)
            xs.append(x / max(np.sqrt(np.square(x[~test]).sum(axis=1).mean()), 1e-12))
        x = np.concatenate(xs, axis=1)
        train = x[~test]
        gram = train @ train.T
        beta = np.linalg.solve(gram + 0.5 * np.eye(len(train)), y[~test])
        pred[test] = x[test] @ train.T @ beta
    return pred


def pair_indices(concepts):
    return np.asarray([ij for c in np.unique(concepts)
                       for ij in combinations(np.flatnonzero(concepts == c), 2)]).T


def compare(scores, outcome, rescue, i, j, pairs):
    diff = outcome[i] - outcome[j]
    guess = np.sign(scores[i] - scores[j])
    keep = diff != 0
    agreement = (1 + np.sign(diff) * guess) / 2
    gain = guess * diff / 2
    valid = np.isfinite(rescue[i]) & np.isfinite(rescue[j])
    rescue_gain = guess[valid] * (rescue[i][valid] - rescue[j][valid]) / 2
    group_success = [np.mean(agreement[keep & (pairs[i] == p)]) for p in np.unique(pairs)
                     if (keep & (pairs[i] == p)).any()]
    rng = np.random.default_rng(SEED)
    confidence = rng.choice(group_success, (5000, len(group_success))).mean(axis=1)
    return dict(pairwise=float(agreement[keep].mean()), n=int(keep.sum()),
                macro_by_event_pair=float(np.mean(group_success)),
                event_pair_interval=np.quantile(confidence, [.025, .975]).tolist(),
                pairwise_gain_log_odds=float(gain.mean()),
                rescue_gain=float(rescue_gain.mean()) if len(rescue_gain) else None,
                n_rescue_pairs=int(valid.sum()))


def main(prospective):
    operations, pooled, rescue, text = load_outcomes(prospective)
    vectors = np.load(V081 / "features_sound.npz")
    vector_index = {s: k for k, s in enumerate(vectors["ids"])}
    acoustic = json.loads((V081 / "acoustic_style_features.json").read_text())
    records = []
    for block, items in load(V126, "omni"):
        for e, target in enumerate(block["targets"]):
            rec = recognition(items, e)
            records.append((block["pair"], target["category"], target["id"],
                            [rec["sound", r] for r in (0, 1)],
                            min(rec.values()) >= np.log(9)))
    pairs, concepts, ids, recog, high = map(np.asarray, zip(*records))
    cov = centered(recog, concepts)
    feature_names = ("entrance", "spread", "final_content")
    embedding = [centered(vectors[key][[vector_index[k + "_sound"] for k in ids]], concepts)
                 for key in feature_names]
    ac = centered([acoustic[k + "_sound"][1:5] for k in ids], concepts)
    bundle = {"recognition": [cov], "acoustic": [cov, ac],
              "embedding": embedding, "all": [cov, ac, *embedding]}
    i, j = pair_indices(concepts)
    output = dict(n_sources=len(ids), n_high_recognition=int(high.sum()), text_event_accuracy=text, operations={},
                  input_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in
                                (V081 / "features_sound.npz", V081 / "acoustic_style_features.json",
                                 (V129 if prospective else V126) / "manifest.json", V126 / "manifest.json")})
    observed_a, observed_b, predicted = {}, {}, {}
    for op in operations:
        a, b = [np.array([np.mean(pooled[k, table, op]) for k in ids]) for table in (0, 1)]
        r = np.array([np.mean(q) if (q := rescue[k, 1, op]) else np.nan for k in ids])
        aa, bb = centered(a, concepts), centered(b, concepts)
        rho = np.corrcoef(aa, bb)[0, 1]
        scores = {"retest_A": a, "recognition_mean": recog.mean(axis=1)}
        scores.update({key: fit_predict(pairs, aa, xs) for key, xs in bundle.items()})
        tight = high[i] & high[j]
        output["operations"][op] = dict(
            retest_pearson=float(rho),
            all={key: compare(pred, b, r, i, j, pairs) for key, pred in scores.items()},
            high_recognition={key: compare(pred, b, r, i[tight], j[tight], pairs)
                              for key, pred in scores.items()})
        observed_a[op], observed_b[op], predicted[op] = a, b, scores["all"]

    def signs(scores, op):
        return np.sign(scores[op][i] - scores[op][j])

    output["per_source"] = {k: dict(concept=concepts[q], pair=int(pairs[q]),
                                    observed={op: observed_b[op][q] for op in operations},
                                    predicted={op: predicted[op][q] for op in operations})
                            for q, k in enumerate(ids)}
    output["crossovers"] = {}
    for x, y in combinations(operations, 2):
        ax, ay = signs(observed_a, x), signs(observed_a, y)
        bx, by = signs(observed_b, x), signs(observed_b, y)
        px, py = signs(predicted, x), signs(predicted, y)
        seen = (ax * ay < 0)
        predicted_flip = tight & (px * py < 0)
        output["crossovers"][f"{x}/{y}"] = dict(
            n_A=int(seen.sum()), confirmed_B=int((seen & (ax == bx) & (ay == by)).sum()),
            n_predicted_high=int(predicted_flip.sum()),
            correct_high=int((predicted_flip & (px == bx) & (py == by)).sum()))
    outfile = HERE / ("prospective.json" if prospective else "retrospective.json")
    outfile.write_text(json.dumps(output, indent=2) + "\n")
    for op, data in output["operations"].items():
        print(op, data["retest_pearson"], {k: round(v["pairwise"],3) for k,v in data["all"].items()})
    print(output["text_event_accuracy"], output["crossovers"])


if __name__ == "__main__":
    main(sys.argv[1] == "prospective")
