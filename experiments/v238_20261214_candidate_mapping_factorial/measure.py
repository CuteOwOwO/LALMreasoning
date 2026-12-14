"""Native single-audio forward with independently varied options and rule."""
import argparse
import importlib.util
import itertools
import json
import platform
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v233_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("model_support", source)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
p, shared = parent.p, parent.shared


def prompt_parts(row, wording):
    phrases = row["options"][::-1] if row["candidate_order"] else row["options"]
    first, second = ("second", "first") if row["mapping"] else ("first", "second")
    if wording == "paraphrase":
        question = f'Which of these was spoken, "{phrases[0]}" or "{phrases[1]}"?\n'
        rule = f"Use A for the {first} phrase and B for the {second} phrase.\n"
    else:
        question = f'Which phrase is spoken: "{phrases[0]}" or "{phrases[1]}"?\n'
        rule = f"A: {first} listed phrase. B: {second} listed phrase.\n"
    return question, rule


def build_prompt(row, condition, wording):
    question, rule = prompt_parts(row, wording)
    body = question + rule if row["prompt_order"] == "q_first" else rule + question
    answer = "Answer with A or B.\n"
    prefix = ""
    if condition == "text":
        prefix = f'The recording says "{row["options"][row["order"]]}".\n'
    elif condition == "position":
        answer = "Answer with 1 for the first listed phrase or 2 for the second listed phrase.\n"
        return question + answer
    elif condition == "rule_query":
        answer = "Which listed phrase is represented by A? Answer 1 for first or 2 for second.\n"
    elif condition == "repeat_rule":
        body += rule
    elif condition == "repeat_candidates":
        body += question
    elif condition == "neutral":
        body += "Read the question above and give your answer.\n"
    return prefix + body + answer


def make_inputs(proc, model, rows, files, condition):
    has_audio = condition != "text"
    if model in {"omni", "qwen2_audio"}:
        if model == "omni":
            start, audio, end = parent.support.START, parent.support.AUDIO, parent.support.SUFFIX
        else:
            start, audio, end = "<|im_start|>user\n", p.AUDIO, p.SUFFIX
        prefix = f"Recording: {audio}\n" if has_audio else ""
        texts = [start + prefix + row["prompt"] + end for row in rows]
        media = {"audio": [p.qwen_wave(path) for path in files], "sampling_rate": 16000} if has_audio else {}
        return proc(text=texts, return_tensors="pt", padding=True, **media)
    messages = []
    for row, path in zip(rows, files, strict=True):
        media = [dict(type="audio", path=str(path))] if has_audio else []
        messages.append([dict(role="user", content=media + [dict(type="text", text=row["prompt"])])])
    if model == "audio_flamingo3":
        templates = proc.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        media = {"audio": [p.qwen_wave(path) for path in files]} if has_audio else {}
        bundle = proc(text=templates, return_tensors="pt", text_kwargs={"padding": True},
                      audio_kwargs={"padding": "max_length"}, **media)
        if has_audio:
            bundle["input_features"] = bundle["input_features"].bfloat16()
        return bundle
    return proc.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt", padding=True)


def read_batch(net, proc, model, rows, files, condition):
    inputs = make_inputs(proc, model, rows, files, condition)
    mask = inputs.get("attention_mask", torch.ones_like(inputs.input_ids))
    if len(rows) > 1 and not bool(mask.all()):
        return [value for row, path in zip(rows, files, strict=True)
                for value in read_batch(net, proc, model, [row], [path], condition)]
    if condition == "neutral":
        assert len(rows) == 1
    labels = "12" if condition in {"position", "rule_query"} else "AB"
    ids = []
    for label in labels:
        encoded = proc.tokenizer.encode(label, add_special_tokens=False)
        assert len(encoded) == 1 and proc.tokenizer.decode(encoded).strip() == label
        ids.extend(encoded)
    logits = net(**inputs.to("cuda"), use_cache=False).logits[:, -1].float().cpu()
    top_ids = logits.argmax(-1).tolist()
    return [dict(row, logits=scores, top=proc.tokenizer.decode([token]).strip(),
                 top_id=token, input_tokens=int(count))
            for row, scores, token, count in zip(rows, logits[:, ids].tolist(), top_ids,
                                                  mask.cpu().sum(1).tolist(), strict=True)]


def factorial(material, condition, wording):
    for batch, _ in shared.task_pairs(material, "single"):
        orders = ("q_first",) if condition == "position" else ("q_first", "m_first")
        orders = ("m_first",) if condition in {"repeat_rule", "repeat_candidates", "neutral"} else orders
        for prompt_order, candidate_order in itertools.product(orders, (0, 1)):
            rows, paths = [], []
            for original, files in batch:
                if condition == "position" and original["mapping"] == 1:
                    continue
                listed_position = original["order"] ^ candidate_order
                if condition == "position":
                    correct = "12"[listed_position]
                elif condition == "rule_query":
                    correct = "12"[original["mapping"]]
                else:
                    correct = "AB"[listed_position ^ original["mapping"]]
                row = dict(original, candidate_order=candidate_order, prompt_order=prompt_order,
                           correct=correct, condition=condition, wording=wording)
                row["prompt"] = build_prompt(row, condition, wording)
                rows.append(row)
                paths.append(files[0])
            yield rows, paths


@torch.inference_mode()
def run(args):
    gpu, weights, _, net, proc, revision = parent.init_model(args.model)
    material = args.material.resolve()
    args.output.mkdir()
    runtime = dict(host=platform.node(), gpu=gpu, weights=weights, revision=revision,
                   seed=2321214 if args.model == "omni" else 2331214,
                   torch=torch.__version__, transformers=p.transformers.__version__,
                   manifest=p.sha(material / "manifest.json"), code=p.sha(Path(__file__)),
                   design=p.sha(args.design), model=args.model, conditions=args.conditions,
                   wording=args.wording, dtype=str(net.dtype), scoring="Native last prompt position, greedy vocabulary top")
    (args.output / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    for condition in args.conditions:
        with (args.output / f"{condition}.jsonl").open("x") as output:
            for index, (rows, paths) in enumerate(factorial(material, condition, args.wording)):
                scores = read_batch(net, proc, args.model, rows, paths, condition)
                for row in scores:
                    output.write(json.dumps(row) + "\n")
                if index % 32 == 31:
                    print(args.model, condition, index + 1, flush=True)
        print(args.model, condition, "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("voxtral", "omni", "qwen2_audio", "audio_flamingo3"))
    parser.add_argument("--material", type=Path, default=p.MATERIAL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=ROOT / "README.md")
    parser.add_argument("--conditions", nargs="+", default=["audio"])
    parser.add_argument("--wording", choices=("original", "paraphrase"), default="original")
    run(parser.parse_args())
