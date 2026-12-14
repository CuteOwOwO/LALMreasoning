"""Reuse the v238 factorial with matched-speaker recordings."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v238_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("factorial", source)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def pairs(material, task):
    assert task == "single"
    items = json.loads((material / "manifest.json").read_text())["items"]
    for i, (a, b) in enumerate(zip(items[::2], items[1::2], strict=True)):
        assert a["speaker"] == b["speaker"] and a["transcript"] != b["transcript"]
        opts = [v["transcript"] for v in (a, b)]
        files = []
        for row in (a, b):
            ref = row["bank"]["0"]["wav"][0]
            file = material / "audio" / ref["file"]
            assert base.p.sha(file) == ref["sha"]
            files.append(file)
        rows = [dict(source=f"{i:02}", speaker=a["speaker"], options=opts, order=o, mapping=m)
                for o, m in itertools.product(range(2), repeat=2)]
        yield [(row, [files[row["order"]]]) for row in rows], rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("voxtral", "omni", "qwen2_audio", "audio_flamingo3"))
    parser.add_argument("--wording", choices=("original", "paraphrase"), required=True)
    args = parser.parse_args()
    args.material = ROOT
    args.design = ROOT / "PLAN.md"
    args.output = ROOT / (args.model + "-" + args.wording)
    args.conditions = ["audio"]
    base.shared.task_pairs = pairs
    if args.model == "audio_flamingo3":
        native = base.read_batch

        def isolated(net, proc, model, rows, files, condition):
            return [result for row, file in zip(rows, files, strict=True)
                    for result in native(net, proc, model, [row], [file], condition)]

        base.read_batch = isolated
    base.run(args)
    (args.output / "launcher.json").write_text(json.dumps(dict(
        measure=base.p.sha(Path(__file__)), isolated_audio=args.model == "audio_flamingo3"), indent=2)+"\n")
