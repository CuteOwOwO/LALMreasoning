"""Patch only the final position's access to a rule computed with irrelevant audio."""
import importlib.util
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v241_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("rule_reminder", source)
reminder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reminder)
base = reminder.base
parent = base.parent
routes = parent.text.routes

WINDOWS = {"9_12": range(9, 13), "14_17": range(14, 18), "18_21": range(18, 22)}


def convert(net, proc, row, path):
    native = base.make_inputs(proc, "voxtral", [row], [path], "audio")
    return base.shared.convert(net, native, "voxtral", "single", False)[0][0]


@torch.inference_mode()
def run():
    p = base.p
    gpu, weights, study, net, proc, revision = parent.init_model("voxtral")
    route = parent.text.TextHandoff(study)
    route.mode = "capture"
    full = range(len(route.index))
    out = ROOT / "voxtral"
    out.mkdir()
    manifest = p.MATERIAL / "manifest.json"
    material = json.loads(manifest.read_text())["items"]
    metadata = dict(gpu=gpu, weights=weights, seed=2331214, revision=revision,
                    manifest=p.sha(manifest), plan=p.sha(ROOT / "PLAN.md"), code=p.sha(Path(__file__)),
                    torch=torch.__version__, transformers=p.transformers.__version__,
                    windows={key: list(v) for key, v in WINDOWS.items()}, scoring="last prompt position")
    (out / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (out / "predictions.jsonl").open("x", buffering=1) as file, route.installed():
        for batch, (rows, paths) in enumerate(base.factorial(p.MATERIAL, "neutral", "original")):
            unrelated = material[(2 * int(rows[0]["source"]) + 2) % len(material)]
            ref = unrelated["bank"]["0"]["wav"][0]
            neutral = p.MATERIAL / "audio" / ref["file"]
            assert p.sha(neutral) == ref["sha"] and neutral not in paths
            for row, path in zip(rows, paths, strict=True):
                row["prompt"] = reminder.matched_prompt(proc, row, path)
                original = convert(net, proc, row, path)
                question, early = base.prompt_parts(row, "original")
                donors = []
                for mapping in (0, 1):
                    _, late = base.prompt_parts(dict(row, mapping=mapping), "original")
                    prompt = early + question + late + "Answer with A or B.\n"
                    donor = convert(net, proc, dict(row, prompt=prompt), neutral)
                    assert all(torch.equal(donor[key], original[key]) for key in ("mask", "pos", "active"))
                    donors.append(donor)
                differing = (donors[0]["ids"] != original["ids"]) | (donors[1]["ids"] != original["ids"])
                changed = differing.nonzero().flatten()
                assert len(changed) and changed[0] > original["mask"].nonzero()[-1] and changed[-1] < len(differing) - 1
                span = torch.arange(changed[0], changed[-1]+1, device="cuda")
                control = torch.arange(changed[0]-len(span), changed[0], device="cuda")
                assert control[0].cpu() > original["mask"].nonzero()[-1]
                def capture(item):
                    route.clean_text = {}
                    value = route.run([item], "capture")
                    return value, route.clean_text
                baseline, own = capture(original)
                def patch(bank, section, layers):
                    route.text_bank, route.text, route.window = bank, section, layers
                    return route.run([original], "route", baseline[2])
                parent.base.compare(baseline, patch(own, span, full), 0.)
                def record(arm, result, mapping=None):
                    entry = base.shared.v226.row_output(result, [row], proc.tokenizer)[0]
                    entry.update(arm=arm, donor_mapping=mapping, span=span.tolist(), donor_audio=neutral.name)
                    if mapping is not None:
                        entry["correct"] = "AB"[row["order"] ^ row["candidate_order"] ^ mapping]
                    file.write(json.dumps(entry) + "\n")
                record("neutral", baseline)
                for mapping, donor in enumerate(donors):
                    _, bank = capture(donor)
                    record("full", patch(bank, span, full), mapping)
                    record("control", patch(bank, control, full), mapping)
                    for name, window in WINDOWS.items():
                        record(name, patch(bank, span, window), mapping)
            if batch % 4 == 3:
                print(batch + 1, flush=True)


if __name__ == "__main__":
    run()
