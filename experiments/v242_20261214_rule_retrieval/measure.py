"""Query the stated rule with a familiar answer format and natural words."""
import importlib.util
import json
from pathlib import Path
import re

import torch

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v238_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("factorial", source)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


@torch.inference_mode()
def run():
    gpu, weights, _, net, proc, revision = base.parent.init_model("voxtral")
    dest = ROOT / "voxtral"
    dest.mkdir()
    p = base.p
    metadata = dict(gpu=gpu, weights=weights, revision=revision, seed=2331214,
                    manifest=p.sha(p.MATERIAL / "manifest.json"), code=p.sha(Path(__file__)),
                    plan=p.sha(ROOT / "PLAN.md"), torch=torch.__version__,
                    transformers=p.transformers.__version__)
    (dest / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for condition in ("label_for_first", "position_for_A"):
        with (dest / (condition + ".jsonl")).open("x") as out:
            for i, (rows, paths) in enumerate(base.factorial(p.MATERIAL, "audio", "original")):
                for row in rows:
                    prefix = row["prompt"].removesuffix("Answer with A or B.\n")
                    row["condition"] = condition
                    if condition == "label_for_first":
                        row["correct"] = "AB"[row["mapping"]]
                        row["prompt"] = prefix + "According to the mapping, which letter stands for the first listed phrase? Answer with A or B.\n"
                    else:
                        row["correct"] = ("first", "second")[row["mapping"]]
                        row["prompt"] = prefix + "According to the mapping, where is the phrase represented by A listed? Answer with the word first or second.\n"
                if condition == "label_for_first":
                    values = base.read_batch(net, proc, "voxtral", rows, paths, "audio")
                else:
                    values = []
                    for row, path in zip(rows, paths, strict=True):
                        bundle = base.make_inputs(proc, "voxtral", [row], [path], "audio").to("cuda")
                        tokens = net.generate(**bundle, do_sample=False, max_new_tokens=8)
                        answer = proc.tokenizer.decode(tokens[0, bundle.input_ids.shape[1]:],
                                                       skip_special_tokens=True).strip()
                        positions = set(re.findall(r"\b(first|second)\b", answer.lower()))
                        values.append(dict(row, text=answer, top=next(iter(positions)) if len(positions) == 1 else None))
                for row in values:
                    out.write(json.dumps(row) + "\n")
                if i % 32 == 31:
                    print(condition, i + 1, flush=True)


if __name__ == "__main__":
    run()
