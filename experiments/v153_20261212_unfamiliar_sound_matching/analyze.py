"""Check complete paired blocks, then estimate effects by resampling sound groups."""
import json
from pathlib import Path
import sys

import numpy as np

from stimuli import digest


def stats(values, rng):
    values = np.asarray(values, dtype=float)
    indices = rng.integers(len(values), size=(5000, len(values)))
    low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return [float(x) for x in (values.mean(), low, high)]


def analyze(directory, model):
    rng = np.random.default_rng(15312)
    manifest = directory / "manifest.json"
    sha = digest(manifest)
    data = json.loads(manifest.read_text())
    runtime = json.loads((directory / f"runtime_{model}.json").read_text())
    assert runtime["manifest"] == sha and runtime["seed"] == data["seed"]
    groups = {}
    descriptions = []
    for block in data["blocks"]:
        result = json.loads((directory / model / f"{block['id']:03}.json").read_text())
        assert result["manifest"] == sha and len(result["rows"]) == len(block["jobs"])
        descriptions_here = []
        for job, row in zip(block["jobs"], result["rows"]):
            audio = job["waves"]
            assert len(audio) == job["prompt"].count("<|AUDIO|>")
            assert bool(audio) == bool(row["audio_tokens"])
            if job["arm"] == "free":
                descriptions_here.append(row["description"].strip())
                continue
            assert all(np.isfinite(row["logits"])) and len(row["logits"]) == 2
            gold = job["gold"]
            answer = job["labels"][gold]
            margin = row["logits"][gold] - row["logits"][1-gold]
            group = groups.setdefault(job["kind"], {}).setdefault(block["id"], {})
            group.setdefault(job["arm"], {})[(job["order"], job["target"])] = (
                float(margin > 0) + .5 * float(margin == 0),
                float(answer == row["top"].strip()),
                margin,
            )
            if job["arm"] == "exact":
                assert audio[2] == audio[gold] and audio[0]["sha"] != audio[1]["sha"]
        if descriptions_here:
            assert len(descriptions_here) == 2
            descriptions.append(dict(block=block["id"], descriptions=descriptions_here))
    if "contour" in groups:
        groups["synthetic"] = {**groups["contour"], **groups["timbre"]}
    summaries, paired = {}, {}
    for kind, blocks in groups.items():
        subsets = list(blocks.values())
        arms = list(subsets[0])
        summaries[kind], paired[kind] = {}, {}
        arrays = {}
        for arm in arms:
            values = []
            for block in subsets:
                records = block[arm]
                assert len(records) == (2 if kind in ("count", "event") else 4)
                if len(records) == 2:
                    values.append([records[(i, int(kind == "count"))] for i in (0, 1)])
                else:
                    values.append([records[(o, t)] for o in (0, 1) for t in (0, 1)])
            values = arrays[arm] = np.asarray(values)
            summaries[kind][arm] = dict(
                blocks=len(values), questions=values.shape[0]*values.shape[1],
                options=stats(values[:, :, 0].mean(axis=1), rng),
                strict=stats(values[:, :, 1].mean(axis=1), rng),
                all_strict=float(values[:, :, 1].all(axis=1).mean()),
                both_targets_option=float(
                    (values[:, :, 0].reshape(-1, 2) == 1).all(axis=1).mean()
                ),
                margin=stats(values[:, :, 2].mean(axis=1), rng),
            )
            if kind in ("count", "event"):
                del summaries[kind][arm]["both_targets_option"]
            else:
                # Balanced target swaps cancel a fixed physical answer bias.
                summaries[kind][arm]["target_swap_log_odds"] = stats(
                    2 * values[:, :, 2].mean(axis=1), rng
                )
        for new in arms:
            for old in ("exact", "direct", "neutral"):
                if old not in arrays or old == new:
                    continue
                n, o = arrays[new], arrays[old]
                paired[kind][f"{new}_vs_{old}"] = dict(
                    strict=stats((n[:, :, 1] - o[:, :, 1]).mean(axis=1), rng),
                    options=stats((n[:, :, 0] - o[:, :, 0]).mean(axis=1), rng),
                    margin=stats((n[:, :, 2] - o[:, :, 2]).mean(axis=1), rng),
                    fixed=int(((n[:, :, 1] == 1) & (o[:, :, 1] == 0)).sum()),
                    regressed=int(((n[:, :, 1] == 0) & (o[:, :, 1] == 1)).sum()),
                )
    interaction = {}
    if "count" in groups:
        assert groups["count"].keys() == groups["event"].keys()
        for metric, column in (("options", 0), ("strict", 1)):
            values = []
            for block_id, event in groups["event"].items():
                count = groups["count"][block_id]
                values.append(np.mean([
                    (event["event"][(order, 0)][column] - event["count"][(order, 0)][column])
                    + (count["count"][(order, 1)][column] - count["event"][(order, 1)][column])
                    for order in (0, 1)
                ]))
            interaction[metric] = stats(values, rng)
    return dict(manifest=sha, summaries=summaries, paired=paired,
                descriptions=descriptions, caption_by_task_interaction=interaction)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    models = sys.argv[2:] or ["audio", "omni"]
    for model in models:
        result = analyze(directory, model)
        path = directory / f"summary_{model}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(model)
        for kind, arms in result["summaries"].items():
            print(kind, {arm: round(100*row["strict"][0], 1) for arm, row in arms.items()})
