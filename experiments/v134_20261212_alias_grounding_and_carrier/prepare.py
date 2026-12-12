"""Choose a symbolic handle independently of the next task, then freeze it."""
from collections import Counter
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = next(HERE.parent.glob("v129_*/manifest.json"))
sys.path.insert(0, str(SOURCE.parent))
from prepare import AUDIO, START, prompt

SEED = 1341212
CODES = ("A", "B")


def freeze(subdir, blocks, **provenance):
    (HERE / subdir).mkdir(exist_ok=True)
    with (HERE / subdir / "manifest.json").open("x") as f:
        json.dump(dict(seed=SEED, blocks=blocks, **provenance), f, separators=(",", ":"))


def recognition_jobs(block):
    jobs = []
    for e, inv in itertools.product(range(2), repeat=2):
        target = block["targets"][e]
        event_names = block["events"][::1-2*inv]
        prefix = (START + f"Target: {AUDIO}\nWhich label describes this sound?\n"
                  f"A: {event_names[0]}\nB: {event_names[1]}\nReply with just the letter.\n")
        jobs.append(dict(event=e, reverse=inv, mode="sound", labels=list(CODES), gold=e ^ inv,
                         prefix=prefix, waves=[dict(path=target["paths"]["sound"], sha=target["sha"]["sound"])]))
    return jobs


def gate_result(block):
    path = HERE / "gate" / f"omni_block_{block['id']:03}.json"
    digest = sha256((HERE / "gate" / "manifest.json").read_bytes()).hexdigest()
    result = json.loads(path.read_bytes())
    assert result["manifest"] == digest
    picks = {}
    for event in range(2):
        rows = np.array([result["rows"][2*event+i]["logits"][::1-2*i] for i in range(2)])
        probs = np.exp(rows - rows.max(axis=1, keepdims=True))
        votes = (probs / probs.sum(axis=1, keepdims=True)).mean(axis=0)
        picks[event] = dict(choice=int(np.argmax(votes)), probabilities=votes.tolist(),
                            both_correct=bool((rows.argmax(axis=1) == event).all()))
    return picks, sha256(path.read_bytes()).hexdigest()


def reasoning_jobs(block, pick):
    jobs = []
    for job in block["jobs"]:
        if job["mode"] != "sound" or job["table"] != 1:
            continue
        e = job["event"]
        clip = block["targets"][e]
        row, col, op, shift = (job[k] for k in ("row_order", "col_order", "task", "shift"))
        waves = job["waves"]
        aliases = CODES[::1-2*(block["id"] % 2)]
        payloads = {
            "sound": ("sound", block["events"], AUDIO, waves),
            "tts": ("tts", block["events"], AUDIO, [dict(path=clip["paths"]["tts"], sha=clip["sha"]["tts"])]),
            "text": ("text", block["events"], clip["phrase"], []),
            "chosen_code": ("text", aliases, aliases[pick[e]["choice"]], []),
            "correct_code": ("text", aliases, aliases[e], []),
        }
        for arm, (mode, events, target, waves) in payloads.items():
            jobs.append(dict(job, arm=arm, mode=mode, waves=waves,
                             independent=pick[e]["both_correct"], choice_correct=pick[e]["choice"] == e,
                             prefix=prompt(target, events, job["labels"], row, col, op, shift, 1 ^ row)))
    return jobs


def main(phase):
    assert phase in ("gate", "reasoning")
    source = SOURCE.read_bytes()
    blocks = []
    counts = Counter()
    hashes = {}
    for block in json.loads(source)["blocks"]:
        pair = block["pair"]
        counts[pair] += 1
        if counts[pair] > 3:
            continue
        if phase == "gate":
            jobs = recognition_jobs(block)
        else:
            picks, hashes[str(block["id"])] = gate_result(block)
            jobs = reasoning_jobs(block, picks)
        blocks.append(dict(block, jobs=jobs))
    assert len(blocks) == 33
    assert sum(len(b["jobs"]) for b in blocks) == (132 if phase == "gate" else 3960)
    freeze(phase, blocks, parent=sha256(source).hexdigest(), gate_result_sha256=hashes)


if __name__ == "__main__":
    main(sys.argv[1])
