"""Render paired electronic sounds, then score a feature without seeing a reference."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import AUDIO, START, RATE, save, write_manifest

OPTIONS = {
    "pitch": ("rises", "falls"),
    "duration": ("long then short", "short then long"),
    "count": ("one beep", "four beeps"),
}
QUESTIONS = {
    "pitch": "Does the pitch rise or fall from the start to the end?",
    "duration": "Which order describes the durations of the two beeps?",
    "count": "How many separate beeps do you hear?",
}
CUES = {
    "pitch": ("pitch direction", "total duration"),
    "duration": ("duration order", "overall pitch"),
    "count": ("beep count", "overall pitch"),
}


def render(feature, side, seconds, hz, overtone, phase, interval):
    t = np.arange(round(RATE * seconds)) / RATE
    u = t / seconds
    freq = np.full_like(t, hz)
    envelope = np.zeros_like(t)
    if feature == "pitch":
        freq *= 2 ** ((u - 0.5) * interval * (1 - 2 * side))
    segments = [(0, 1)]
    if feature == "duration":
        cut = [0.68, 0.32][side]
        segments = [(0, cut - 0.04), (cut + 0.04, 1)]
    if feature == "count" and side:
        segments = [(j / 4, (j + 1) / 4 - 0.085) for j in range(4)]
    for start, end in segments:
        envelope += np.clip(np.minimum(u - start, end - u) * seconds / .015, 0, 1)
    angle = 2 * np.pi * np.cumsum(freq) / RATE + phase
    signal = envelope * (np.sin(angle) + overtone * np.sin(2 * angle))
    signal *= .18 / np.sqrt(np.mean(signal ** 2))
    return np.pad(signal, (2400, 2400))


def single_jobs(feature, clips):
    jobs = []
    for mapping, side in itertools.product(range(2), repeat=2):
        words = OPTIONS[feature]
        prompt = (f"{START}{AUDIO}\n{QUESTIONS[feature]}\nA: {words[mapping]}\n"
                  f"B: {words[1-mapping]}\nReply with just A or B.\n")
        jobs.append(dict(arm="feature", mapping=mapping, side=side, gold=mapping ^ side,
                         prompt=prompt, waves=[clips[side]]))
    return jobs


def make_blocks(directory, seed, features, n, abx=False):
    rng = np.random.default_rng(seed)
    blocks = []
    for feature in features:
        for _ in range(n):
            idx = len(blocks)
            params = [rng.uniform(1.1, 2.3), rng.uniform(220, 660), rng.uniform(.06, .4),
                      rng.uniform(0, 6), rng.uniform(.8, 1.8)]
            clips = [save(directory, f"{idx:03}_{i}", render(feature, i, *params))
                     for i in range(2)]
            jobs = single_jobs(feature, clips)
            if abx:
                for arm, order, target in itertools.product(("raw", "cue", "irrelevant"), range(2), range(2)):
                    cue = ""
                    if arm != "raw":
                        attribute = CUES[feature][int(arm == "irrelevant")]
                        cue = f"Pay attention to the {attribute}. "
                    prompt = (f"{START}Reference A: {AUDIO}\nReference B: {AUDIO}\nTarget: {AUDIO}\n"
                              f"{cue}Which reference is an exact copy of the target? Reply with just A or B.\n")
                    jobs.append(dict(arm=arm, order=order, target=target, gold=order ^ target,
                                     prompt=prompt, waves=[clips[order], clips[1-order], clips[target]]))
            blocks.append(dict(id=idx, feature=feature, params=params, clips=clips, jobs=jobs))
    return blocks


def unpack(directory):
    from stimuli import digest
    manifest = directory / "manifest.json"
    data = json.loads(manifest.read_text())
    signature = digest(manifest)
    result = []
    for block in data["blocks"]:
        rows = json.loads((directory / "omni" / f"{block['id']:03}.json").read_text())
        assert rows["manifest"] == signature and len(rows["rows"]) == len(block["jobs"])
        jobs = []
        for job, row in zip(block["jobs"], rows["rows"]):
            score = row["logits"][0] - row["logits"][1]
            pred = int(score < 0)
            jobs.append(dict(**job, score=score, pred=pred, ok=int(pred == job["gold"]),
                             top_ok=int(row["top"].strip() == "AB"[job["gold"]])))
        result.append((block, jobs))
    return result


def summarize():
    metrics = {}
    for feature in OPTIONS:
        samples = [jobs for block, jobs in unpack(HERE) if block["feature"] == feature]
        metrics[feature] = dict(complete=sum(all(j["ok"] for j in js) for js in samples),
                                correct=sum(j["ok"] for js in samples for j in js),
                                full_vocab_correct=sum(j["top_ok"] for js in samples for j in js))
    selected = max(OPTIONS, key=lambda f: (metrics[f]["complete"], metrics[f]["correct"]))
    result = dict(metrics=metrics, selected=selected, dev_pass=metrics[selected]["complete"] >= 4)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        summarize()
    else:
        assert not (HERE / "manifest.json").exists()
        write_manifest(HERE, 1641213, make_blocks(HERE, 1641213, OPTIONS, 6))
