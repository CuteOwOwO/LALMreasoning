"""Join frozen audio and text trials, grouping repeated observations by episode."""
import json
from collections import Counter, defaultdict
import re
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIO = next(HERE.parent.glob("v159_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import digest


def load(directory):
    path = directory / "manifest.json"
    content = json.loads(path.read_text())
    manifest_hash = digest(path)
    runtime = json.loads((directory / "runtime_omni.json").read_text())
    assert runtime["manifest"] == manifest_hash and runtime["seed"] == content["seed"]
    for block in content["blocks"]:
        result = json.loads((directory / "omni" / f"{block['id']:03}.json").read_text())
        assert result["manifest"] == manifest_hash and len(result["rows"]) == len(block["jobs"])
        yield block, zip(block["jobs"], result["rows"])


def features(text):
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return set(words) | {" ".join(pair) for pair in zip(words, words[1:])}


def overlap(query, item):
    return len(query & item) / max(1, len(query | item))


def stats(array, rng):
    arr = np.asarray(array, dtype=float)
    sample = rng.integers(len(arr), size=(20000, len(arr)))
    low, high = np.quantile(arr[sample].mean(axis=1), [.025, .975])
    return [float(v) for v in (arr.mean(), low, high)]


def measure(entries):
    comparisons = defaultdict(dict)
    correct = []
    logs = []
    for (prompt, order, target), (job, value) in sorted(entries.items()):
        assert len(value["logits"]) == 2 and all(np.isfinite(value["logits"]))
        logits = value["logits"]
        gold = job["gold"]
        comparison = comparisons[prompt, order]
        assert gold not in comparison
        comparison[gold] = logits[0]-logits[1]
        correct.append(job["labels"][gold] == value["top"].strip())
        logs.append(logits[gold]-logits[1-gold])
    differences = [x[0]-x[1] for x in comparisons.values()]
    return dict(
        strict=float(np.mean(correct)),
        paired_rank=float(np.mean([(int(x > 0)+.5*int(x == 0)) for x in differences])),
        contrast=float(np.mean(differences)),
        bias=float(np.mean([.5*(x[0]+x[1]) for x in comparisons.values()])),
        both_strict=float(np.mean(np.asarray(correct).reshape(-1, 2).all(axis=1))),
        correct_count=int(sum(correct)), trials=len(correct),
    )


def main():
    audio = list(load(AUDIO))
    text = list(load(HERE))
    assert len(audio) == len(text)
    rng = np.random.default_rng(159160)
    observations = defaultdict(lambda: defaultdict(list))
    examples = []
    for (block, audio_rows), (text_block, text_rows) in zip(audio, text, strict=True):
        assert block["id"] == text_block["id"]
        descriptions = {}
        by_pair = defaultdict(lambda: defaultdict(dict))
        for job, value in audio_rows:
            if job["arm"] == "free":
                assert value["audio_tokens"] > 0
                descriptions[job["clip"], job["description_prompt"]] = value["description"].strip()
            else:
                assert value["audio_tokens"] > 0
                if job["arm"] == "three":
                    assert job["waves"][2] == job["waves"][job["gold"]]
                key = 0, job["order"], job["target"]
                by_pair[job["pair_id"]][job["arm"]][key] = job, value
        for job, value in text_rows:
            assert value["audio_tokens"] == 0
            key = job["prompt_id"], job["order"], job["target"]
            by_pair[job["pair_id"]][job["arm"]][key] = job, value
        for i, (kind, names) in enumerate(block["pairs"]):
            desc = [[descriptions[name, q] for q in range(2)] for name in names]
            arms = {arm: measure(rows) for arm, rows in by_pair[i].items()}
            text_trials = by_pair[i]["cross_description"]
            overlap_score = []
            for (prompt, order, target), (job, _) in text_trials.items():
                query = features(desc[target][1-prompt])
                refs = [features(desc[index][prompt]) for index in (order, 1-order)]
                gold = job["gold"]
                contrast = overlap(query, refs[gold]) - overlap(query, refs[1-gold])
                overlap_score.append(int(contrast > 0)+.5*int(contrast == 0))
            same = [desc[0][q].casefold() == desc[1][q].casefold() for q in (0, 1)]
            info = dict(block=block["id"], kind=kind, pair=i, desc=desc, exact_caption_collision=same,
                        overlap_text_accuracy=float(np.mean(overlap_score)), arms=arms)
            observations[kind][block["id"]].append(info)
            if kind in ("contour", "timbre"):
                observations["synthetic"][block["id"]].append(info)
            examples.append(info)
    table = {}
    for kind, blocks in observations.items():
        groups = list(blocks.values())
        entry = dict(episodes=len(groups), pairs=sum(map(len, groups)))
        entry["overlap_text_accuracy"] = stats([
            np.mean([r["overlap_text_accuracy"] for r in rows]) for rows in groups], rng)
        entry["both_caption_prompts_collide"] = sum(all(r["exact_caption_collision"]) for rows in groups for r in rows)
        entry["arms"] = {}
        for arm in groups[0][0]["arms"]:
            entry["arms"][arm] = {
                metric: stats([np.mean([r["arms"][arm][metric] for r in rs]) for rs in groups], rng)
                for metric in ("strict", "paired_rank", "both_strict", "contrast", "bias")
            }
        for caption_arm in ("cross_description", "identical_description"):
            entry[f"three_minus_{caption_arm}"] = stats([
                np.mean([r["arms"]["three"]["strict"] - r["arms"][caption_arm]["strict"]
                         for r in rows]) for rows in groups], rng)
            entry[f"three_minus_{caption_arm}_paired_rank"] = stats([
                np.mean([r["arms"]["three"]["paired_rank"] - r["arms"][caption_arm]["paired_rank"]
                         for r in rows]) for rows in groups], rng)
        entry["description_collision_strata"] = {}
        for name, collapsed in (("two_prompts_collide", True), ("at_least_one_differs", False)):
            subset = [[r for r in rows if all(r["exact_caption_collision"]) == collapsed]
                      for rows in groups]
            subset = [rows for rows in subset if rows]
            if subset:
                entry["description_collision_strata"][name] = dict(
                    episodes=len(subset),
                    three_strict=stats([
                        np.mean([r["arms"]["three"]["strict"] for r in rows])
                        for rows in subset], rng),
                    three_rank=stats([
                        np.mean([r["arms"]["three"]["paired_rank"] for r in rows])
                        for rows in subset], rng),
                )
        # A physical A-bias has the same sign in each mapping. A meaning-level
        # Yes bias pulls in opposite directions once the labels are exchanged.
        entry["yes_bias_log_odds"] = stats([
            np.mean([.5*(r["arms"]["two_0"]["bias"] - r["arms"]["two_1"]["bias"]) for r in rows])
            for rows in groups], rng)
        entry["physical_a_bias_log_odds"] = stats([
            np.mean([.5*(r["arms"]["two_0"]["bias"] + r["arms"]["two_1"]["bias"]) for r in rows])
            for rows in groups], rng)
        table[kind] = entry
    count = Counter(row["kind"] for row in examples)
    print("versus text", dict(count))
    for kind, info in table.items():
        print(kind, f"both prompts collide {info['both_caption_prompts_collide']}/{info['pairs']}",
              {k: [round(v["strict"][0]*100, 1), round(v["paired_rank"][0]*100, 1)]
               for k, v in info["arms"].items()})
    for path, value in [(HERE/"joined_summary.json", table), (HERE/"joined_pairs.json", examples)]:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
