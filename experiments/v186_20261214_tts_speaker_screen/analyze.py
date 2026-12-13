"""Verify the dataset and score speaker decisions from the raw per-question logs."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("omni", "audio")
CONDITIONS = ("cross_sentence", "exact_copy")


def read(path):
    return json.loads(path.read_bytes())


def check_material(data):
    rms = []
    for block in data["blocks"]:
        for c in block["clips"]:
            path = HERE/c["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == c["sha"]
            with wave.open(str(path), "rb") as f:
                assert (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()) == (1, 2, 16000, 48000)
                y = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float)/32767
            rms.append(float(np.sqrt(np.mean(y*y))))
        for j in block["jobs"]:
            a, b = j["waves"]
            different = int(a["voice"] != b["voice"])
            assert different == j["different"]
            assert j["gold"] == (different ^ j["mapping"])
            assert (a["sentence"] != b["sentence"]) == (j["condition"] == "cross_sentence")
            assert (a["sha"] == b["sha"]) == (j["condition"] == "exact_copy" and not different)
            assert f"A: {('two different voices' if j['mapping'] else 'same voice')}." in j["prompt"]
            assert not any(t in j["prompt"] for t in block["texts"])
    assert len(rms) == 48 and np.allclose(rms, .04, atol=.00001)
    return dict(wavs=len(rms), min_rms=min(rms), max_rms=max(rms))


def measure(items):
    selected = Counter()
    states = defaultdict(list)
    comparisons = defaultdict(dict)
    config = defaultdict(list)
    for block, j, p in items:
        key = (block, j["speaker"], j["order"], j["mapping"])
        top = p["top"].strip()
        correct = top == j["labels"][j["gold"]]
        d = p["logits"][0]-p["logits"][1]
        assert np.isfinite(d) and p["audio_tokens"] > 0
        if j["mapping"]:
            d = -d
        truth = j["different"]
        selected[top] += 1
        states[truth].append(correct)
        comparisons[key][truth] = correct, d
        config[key[:2]].append(correct)
    assert all(len(v) == 2 for v in comparisons.values())
    assert all(len(v) == 8 for v in config.values())
    contrasts = [pair[0][1]-pair[1][1] for pair in comparisons.values()]
    both = sum(p[0][0] and p[1][0] for p in comparisons.values())
    return dict(correct=sum(sum(v) for v in states.values()), trials=len(items),
                same=[sum(states[0]), len(states[0])],
                different=[sum(states[1]), len(states[1])],
                both=[both, len(comparisons)],
                all_eight=[sum(all(v) for v in config.values()), len(config)],
                paired_rank_counts=dict(higher=sum(d > 0 for d in contrasts), tied=sum(d == 0 for d in contrasts),
                                        lower=sum(d < 0 for d in contrasts)),
                selected=dict(selected))


def score(model, data, mhash):
    runtime = read(HERE/f"runtime_{model}.json")
    assert runtime["manifest"] == mhash and runtime["seed"] == data["seed"]
    records = defaultdict(list)
    per_voice = defaultdict(list)
    for b in data["blocks"]:
        p = read(HERE/model/f"{b['id']:03}.json")
        assert p["manifest"] == mhash and len(p["rows"]) == len(b["jobs"])
        for job, pred in zip(b["jobs"], p["rows"], strict=True):
            condition = job["condition"]
            record = b["id"], job, pred
            records[condition].append(record)
            if condition == "cross_sentence":
                per_voice["/".join(b["voices"])].append(record)
    m = {c: measure(records[c]) for c in CONDITIONS}
    main = m["cross_sentence"]
    assert main["trials"] == m["exact_copy"]["trials"] == 192
    m["passed"] = main["both"][0] >= 48 and all(main[k][0]/main[k][1] >= .7 for k in ("same", "different"))
    m["cross_by_voice_pair"] = {name: measure(entries) for name, entries in sorted(per_voice.items())}
    return m


def main(model_args):
    path = HERE/"manifest.json"
    data = read(path)
    report = dict(material=check_material(data), models={})
    manifest_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    for model in model_args:
        assert model in MODELS
        report["models"][model] = score(model, data, manifest_hash)
    if tuple(model_args) == MODELS:
        with (HERE/"summary.json").open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
