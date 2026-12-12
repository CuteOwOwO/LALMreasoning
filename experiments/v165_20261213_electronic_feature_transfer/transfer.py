"""Hold out new pairs and separate audio comparison from self-produced symbol use."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEV = next(HERE.parent.glob("v164_*"))
sys.path.insert(0, str(DEV))
from prepare import OPTIONS, START, make_blocks, unpack, write_manifest
from stimuli import digest

SEED = 1651213
TEXT = HERE / "records"


def make_audio():
    assert not (HERE / "manifest.json").exists()
    selected = json.loads((DEV / "results.json").read_text())["selected"]
    blocks = make_blocks(HERE, SEED, [selected], 24, abx=True)
    dev_hashes = {c["sha"] for b in json.loads((DEV / "manifest.json").read_text())["blocks"]
                  for c in b["clips"]}
    new_hashes = {c["sha"] for b in blocks for c in b["clips"]}
    assert len(new_hashes) == 48 and not dev_hashes.intersection(new_hashes)
    write_manifest(HERE, SEED, blocks, development=digest(DEV / "results.json"))


def make_records():
    TEXT.mkdir(exist_ok=True)
    assert not (TEXT / "manifest.json").exists()
    blocks = []
    for b, rows in unpack(HERE):
        values = {(j["mapping"], j["side"]): j["pred"] ^ j["mapping"] for j in rows
                  if j["arm"] == "feature"}
        words = OPTIONS[b["feature"]]
        jobs = []
        for arm, order, target in itertools.product(("self", "oracle"), range(2), range(2)):
            for mapping in (range(2) if arm == "self" else [0]):
                ids = [order, 1-order, target]
                if arm == "self":
                    ids = [values[mapping, order], values[mapping, 1-order], values[1-mapping, target]]
                a, bword, x = [words[i] for i in ids]
                prompt = (f"{START}Reference A: {a}\nReference B: {bword}\nTarget: {x}\n"
                          "Which reference has the same feature record as the target? Reply with just A or B.\n")
                jobs.append(dict(arm=arm, mapping=mapping, order=order, target=target,
                                 gold=order ^ target, symbols=ids, prompt=prompt, waves=[]))
        blocks.append(dict(id=b["id"], source=digest(HERE / "omni" / f"{b['id']:03}.json"), jobs=jobs))
    write_manifest(TEXT, SEED, blocks, audio_manifest=digest(HERE / "manifest.json"))


def summarize_arm(rows):
    metrics = dict(accuracy=np.mean([j["ok"] for j in rows]),
                   full_vocab=np.mean([j["top_ok"] for j in rows]))
    ranking, both = [], []
    groups = {(j.get("mapping", 0), j["order"]) for j in rows}
    for mapping, order in sorted(groups):
        pair = sorted([j for j in rows if j.get("mapping", 0) == mapping and j["order"] == order],
                      key=lambda j: j["gold"])
        assert len(pair) == 2 and [j["gold"] for j in pair] == [0, 1]
        gap = pair[0]["score"] - pair[1]["score"]
        ranking.append((int(gap > 0) + int(gap >= 0)) / 2)
        both.append(all(j["ok"] for j in pair))
    return dict(**metrics, ranking=np.mean(ranking), both=np.mean(both))


def analyze():
    records = []
    for (b, rows), (text_block, text_rows) in zip(unpack(HERE), unpack(TEXT), strict=True):
        assert b["id"] == text_block["id"] and text_block["source"] == digest(HERE / "omni" / f"{b['id']:03}.json")
        singles = [j for j in rows if j["arm"] == "feature"]
        arms = {arm: summarize_arm([j for j in rows + text_rows if j["arm"] == arm])
                for arm in ("raw", "cue", "irrelevant", "self", "oracle")}
        records.append(dict(id=b["id"], passed=all(j["ok"] for j in singles),
                            single_correct=sum(j["ok"] for j in singles),
                            single_full_vocab=sum(j["top_ok"] for j in singles), arms=arms))
    def subset(group):
        if not group:
            return None
        return {arm: {metric: np.mean([r["arms"][arm][metric] for r in group])
                      for metric in values} for arm, values in group[0]["arms"].items()}
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(records), size=(20000, len(records)))
    differences = {}
    for a, b in [("cue", "raw"), ("cue", "irrelevant"), ("self", "raw")]:
        x = np.array([r["arms"][a]["accuracy"] - r["arms"][b]["accuracy"] for r in records])
        differences[f"{a} minus {b}"] = [x.mean(), *np.quantile(x[indices].mean(axis=1), [.025, .975])]
    passed = [r for r in records if r["passed"]]
    result = dict(feature=json.loads((DEV / "results.json").read_text())["selected"],
                  single_correct=sum(r["single_correct"] for r in records),
                  single_full_vocab=sum(r["single_full_vocab"] for r in records),
                  passed=len(passed), all=subset(records), passing=subset(passed),
                  differences=differences, pairs=records)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    {"audio": make_audio, "records": make_records, "analyze": analyze}[sys.argv[1]]()
