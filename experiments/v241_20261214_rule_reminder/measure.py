"""Behavioral restoration with token-count matched neutral text."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v238_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("factorial", source)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

NEUTRAL = (
    "This is a question about a recording.\n",
    "This is a short question about a recording.\n",
    "This is a short question about the recording you heard.\n",
    "This is a short question about the recording in this example.\n",
    "The following response will be part of the transcript of this conversation.\n",
    "The following response will appear as part of the transcript of this particular conversation.\n",
    "The following response will appear as part of the transcript of this particular conversation about a recording.\n",
    "This question is part of a short conversation about the recording included here.\n",
)


def matched_prompt(proc, row, path):
    question, rule = base.prompt_parts(row, "original")
    target = base.build_prompt(row, "repeat_rule", "original")
    encode = lambda value: proc.tokenizer.encode(value, add_special_tokens=False)
    suffix = "Answer with A or B.\n"
    n = len(encode(target))
    adjusted = next(rule + question + filler + suffix for filler in NEUTRAL
                    if len(encode(rule + question + filler + suffix)) == n)
    a = base.make_inputs(proc, "voxtral", [dict(row, prompt=target)], [path], "audio")
    b = base.make_inputs(proc, "voxtral", [dict(row, prompt=adjusted)], [path], "audio")
    assert a.input_ids.shape == b.input_ids.shape
    return adjusted


@torch.inference_mode()
def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    gpu, weights, _, net, proc, revision = base.parent.init_model("voxtral")
    args.output.mkdir()
    p = base.p
    metadata = dict(gpu=gpu, weights=weights, revision=revision, model="voxtral", seed=2331214,
                    torch=torch.__version__, transformers=p.transformers.__version__,
                    manifest=p.sha(p.MATERIAL / "manifest.json"), code=p.sha(Path(__file__)),
                    design=p.sha(ROOT / "README.md"), scoring="Native last prompt position")
    (args.output / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for condition in ("repeat_rule", "neutral", "repeat_candidates"):
        with (args.output / (condition + ".jsonl")).open("x") as out:
            for i, (rows, paths) in enumerate(base.factorial(p.MATERIAL, condition, "original")):
                if condition == "neutral":
                    for row, path in zip(rows, paths, strict=True):
                        row["prompt"] = matched_prompt(proc, row, path)
                for result in base.read_batch(net, proc, "voxtral", rows, paths, "audio"):
                    out.write(json.dumps(result) + "\n")
                if i % 16 == 15:
                    print(condition, i + 1, flush=True)


if __name__ == "__main__":
    run()
