"""Paired native multi-audio/text episodes. Preserve and validate each completed block."""
import itertools
import json
import os
from pathlib import Path
import socket
import sys
from functools import lru_cache

import librosa
import numpy as np
import torch
import transformers

HERE = Path(__file__).resolve().parent
V81 = next(HERE.parent.glob("v081_*"))
sys.path.insert(0, str(V81))
from common import DESCRIPTIONS, KEYS, REVISION, sha, write
from measure import ensure_gpu_idle
from engine import AUDIO, MODEL, START, Runner

SEED = 841211
NAMES = ("David", "Ben")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
INTRO = "Assign each target to the same reviewer as the example of the same event category. Use only the current assignments.\n"
MANIFEST = V81 / "manifest.json"


def blocks():
    rows = sorted(json.loads(MANIFEST.read_text()), key=lambda r: r["id"])
    used = set()
    chosen = {}
    for key in KEYS[:24]:
        for fold in (1, 5):
            selected = []
            for row in rows:
                if row["category"] == key and row["fold"] == fold and row["source"] not in used:
                    selected.append(row)
                    used.add(row["source"])
                    if len(selected) == 2:
                        break
            assert len(selected) == 2
            chosen[key, fold] = selected
    for pair in range(12):
        keys = (KEYS[pair], KEYS[pair + 12])
        for rep in range(2):
            yield pair, rep, [chosen[k, 1][rep] for k in keys], [chosen[k, 5][rep] for k in keys]


@lru_cache(maxsize=96)
def waveform(path, digest):
    assert sha(path) == digest
    return librosa.load(path, sr=16000)[0]


def episode(examples, target, order, inv, rules, query):
    waves = []

    def render(row, mode, is_target=False):
        if mode == "text":
            return row["phrase"] if is_target else DESCRIPTIONS[row["category"]]
        waves.append(waveform(row["paths"]["sound"], row["sha"]["sound"]))
        return AUDIO

    prompt = START + INTRO
    for pos in range(2):
        idx = pos ^ order
        prompt += f"Example {pos + 1}: {render(examples[idx], rules)}\nReviewer: {NAMES[idx ^ inv]}\n"
    prompt += f"Target: {render(target, query, True)}\n"
    return prompt, waves


@torch.inference_mode()
def score(model, prompt, waves, question, labels, gold):
    text = prompt + question + SUFFIX
    args = dict(audio=waves, sampling_rate=16000) if waves else {}
    inp = model.proc(text=text, return_tensors="pt", **args).to("cuda")
    ids = inp.input_ids[0]
    audio_id = model.net.config.audio_token_index
    runs = (ids == audio_id) & (torch.roll(ids, 1) != audio_id)
    assert int(runs.sum()) == len(waves)
    prefix = model.ids(SUFFIX)
    endings = [model.ids(SUFFIX + name) for name in labels]
    assert all(x[:-1] == prefix for x in endings)
    candidates = [x[-1] for x in endings]
    logits = model.net(**inp, use_cache=False).logits[0, -1].float()
    probs = logits.softmax(0)
    values = logits[candidates].tolist()
    full_top = int(logits.argmax())
    return dict(question=question, labels=labels, gold=gold, logits=values,
                probs=probs[candidates].tolist(), top=model.proc.tokenizer.decode([full_top]),
                tokens=len(ids), audio_segments=len(waves))


def evaluate(model, examples, targets):
    out = []
    for t, order, inv, rules, query in itertools.product(range(2), range(2), range(2),
                                                          ("text", "sound"), ("text", "sound")):
        prompt, waves = episode(examples, targets[t], order, inv, rules, query)

        def record(kind, ask, labels, gold, option_order=0):
            val = score(model, prompt, waves, ask, labels, gold)
            out.append(dict(kind=kind, t=t, order=order, inv=inv, rules=rules, query=query,
                            option_order=option_order, **val))

        record("assignment", "Which reviewer is assigned to the target? Reply with just David or Ben.",
               NAMES, t ^ inv)
        if (rules, query, inv) != ("sound", "sound", 0):
            continue
        for pos, idx in (("Example 1", order), ("Example 2", 1 ^ order), ("Target", t)):
            for reverse in range(2):
                descriptions = [DESCRIPTIONS[x["category"]] for x in examples][::1-2*reverse]
                ask = f"What event is in {pos}? A: {descriptions[0]}. B: {descriptions[1]}. Reply with just A or B."
                record(pos, ask, ("A", "B"), idx ^ reverse, reverse)
            if pos != "Target":
                record(pos + " reviewer", f"Which reviewer is listed for {pos}? Reply with just David or Ben.",
                       NAMES, idx)
    return out


def main():
    resource = ensure_gpu_idle()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = Runner()
    data = list(blocks())
    runtime = dict(host=socket.gethostname(), resource=resource, torch=torch.__version__,
                   transformers=transformers.__version__, dtype=str(next(model.net.parameters()).dtype),
                   revision=REVISION, seed=SEED, device=os.environ["CUDA_VISIBLE_DEVICES"],
                   hashes={str(p): sha(p) for p in [MANIFEST, Path(__file__), HERE/"README.md",
                           *sorted(MODEL.glob("*.safetensors"))]})
    runtime_path = HERE / "runtime.json"
    if not runtime_path.exists():
        write(runtime_path, runtime)
    for pair, rep, examples, targets in data:
        path = HERE / f"block_{pair:02d}_{rep}.json"
        if path.exists():
            assert len(json.loads(path.read_text())["results"]) == 64
            continue
        out = evaluate(model, examples, targets)
        assert len(out) == 64
        write(path, dict(pair=pair, rep=rep, examples=examples, targets=targets, results=out))
        print("complete", pair, rep, flush=True)


if __name__ == "__main__":
    main()
