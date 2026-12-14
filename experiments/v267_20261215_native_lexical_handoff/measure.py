"""Use the same clean-donor intervention on the four matched audio models."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent


def load(version):
    path = next(ROOT.parent.glob(f"{version}_*")) / "measure.py"
    spec = importlib.util.spec_from_file_location(f"parent_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


native = load("v261")
lexical = load("v233")


@torch.inference_mode()
def main(model):
    gpu, weights, study, net, proc, revision = lexical.init_model(model)
    route = native.Handoff(study)
    chosen = json.loads((lexical.ROOT / model / "selection.json").read_text())["window"]
    lo, hi = min(chosen), max(chosen)
    depth = len(route.index)
    assert hi - lo == 3
    windows = dict(window=set(chosen), all=set(range(depth)))
    if lo >= 4:
        windows["earlier"] = set(range(lo-4, lo))
    if hi+4 < depth:
        windows["later"] = set(range(hi+1, hi+5))
    folder = ROOT / model
    folder.mkdir(exist_ok=True)
    material = lexical.p.MATERIAL
    runtime = folder / "runtime.json"
    if not runtime.exists():
        lexical.support.write(runtime, dict(gpu=gpu, weights=weights, revision=revision, host=platform.node(),
            seed=2331214, torch=torch.__version__, transformers=lexical.p.transformers.__version__,
            code=lexical.p.sha(Path(__file__)), design=lexical.p.sha(ROOT / "PLAN.md"), chosen=chosen,
            windows={k: sorted(v) for k, v in windows.items()},
            manifest=lexical.p.sha(material / "manifest.json")))
    for batch_index, (batch, meta) in enumerate(lexical.shared.task_pairs(material, "single")):
        target = folder / f"{batch_index:02}.json"
        if target.exists():
            continue
        started = time.monotonic()
        rows = []
        checks = []
        for x, y, subset, _ in lexical.prepare(model, study, net, proc, batch, meta):
            def record(name, case, mode="route"):
                z = route.run(case, mode)
                rows.extend(dict(r, arm=name) for r in lexical.shared.v226.row_output(z, subset, proc.tokenizer))
                return z
            with route.installed():
                route.text = native.routes.query_indices(x[0]["mask"])["after_audio"]
                route.settings = None
                reference = record("X", x, "capture")
                reversal = record("Y", y, "capture")
                route.clean = reference[2]
                route.settings = (reference[2], windows["all"], (0, 1, 1), False)
                checks.append(native.base.compare(reference, record("sham", x), 0.))
                for name, window in windows.items():
                    route.settings = (reversal[2], window, (0, 1, 1), False)
                    record(name, x)
        lexical.support.write(target, dict(rows=rows, checks=checks))
        print(model, batch_index, round(time.monotonic()-started, 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
