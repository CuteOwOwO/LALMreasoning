"""Compare final-query dependence and layer-window interactions on one lexical task."""
import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path
import platform
import time

import torch

ROOT = Path(__file__).resolve().parent


def load(version, name):
    path = next(ROOT.parent.glob(f"{version}_*")) / "measure.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


previous = load("v267", "native_lexical")
native, lexical = previous.native, previous.lexical
FLAGS = {"0": (0, 0, 0), "K": (0, 1, 0), "V": (0, 0, 1), "KV": (0, 1, 1)}


class LayerHandoff(native.Handoff):
    patches = {}
    clamp_at = frozenset()
    supply = None

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        layer = self.index.get(module)
        self.settings = None
        self.clean_query = None
        if self.mode != "capture" and (layer in self.patches or layer in self.clamp_at):
            self.settings = (self.supply, {layer}, FLAGS[self.patches.get(layer, "0")], False)
            if layer in self.clamp_at:
                self.clean_query = self.clean
        return super().attention(module, q, k, v, mask, *args, **kwargs)


def interventions(chosen, depth, full):
    window = set(chosen)
    before = set(range(min(window)))
    after = set(range(max(window)+1, depth))
    nearby = set(range(max(window)+1, min(max(window)+5, depth)))
    pairs = [(i, j) for i in chosen for j in sorted(window | nearby) if i < j]
    conditions = {}

    def add(label, layers=(), component="KV", clamp=()):
        conditions[label] = ({j: component for j in layers}, set(clamp))

    for flags in itertools.product((0, 1), repeat=3):
        add("route_" + "".join(map(str, flags)), set().union(*[a for a, b in zip((before, window, after), flags) if b]))
    for component in ("K", "V"):
        add(f"window_{component}", window, component)
    for name, clamp in (("within", window), ("after", nearby), ("both", window | nearby)):
        add(f"window_V_clamp_{name}", window, "V", clamp)
    add("sham_Q", clamp=window | nearby)
    for i in chosen:
        for component in ("K", "V"):
            add(f"{component}_{i}", [i], component)
    for i, j in pairs:
        add(f"V_{i}_clamp_{j}", [i], "V", [j])
        if j in window:
            conditions[f"V_{i}_K_{j}"] = ({i: "V", j: "K"}, set())
            conditions[f"V_{i}_K_{j}_clamp"] = ({i: "V", j: "K"}, {j})
    if full:
        for i in range(depth):
            add(f"single_{i}", [i])
        for i in range(depth-3):
            add(f"four_{i}", range(i, i+4))
    else:
        for i in (min(window)-4, min(window), max(window)+1):
            if 0 <= i <= depth-4:
                add(f"four_{i}", range(i, i+4))
    return conditions


def run_trials(model, study, net, proc, batch, meta, chosen, conditions):
    route = LayerHandoff(study)
    rows, checks = [], []
    for x, y, subset, _ in lexical.prepare(model, study, net, proc, batch, meta):
        def record(name, cases=x, mode="route"):
            values = route.run(cases, mode)
            rows.extend(dict(r, arm=name) for r in lexical.shared.v226.row_output(values, subset, proc.tokenizer))
            return values

        with route.installed():
            route.text = native.routes.query_indices(x[0]["mask"])["after_audio"]
            original = record("X", x, "capture")
            donor = record("Y", y, "capture")
            route.clean = original[2]
            route.supply = donor[2]
            route.patches = {j: "KV" for j in chosen}
            route.supply = original[2]
            checks.append(native.base.compare(original, record("sham_KV"), 0.))
            route.supply = donor[2]
            for name, (patches, clamp) in conditions.items():
                route.patches, route.clamp_at = patches, clamp
                result = record(name)
                if name in ("sham_Q", "route_000"):
                    checks.append(native.base.compare(original, result, 0.))
    return dict(rows=rows, checks=checks)


@torch.inference_mode()
def main(model, out, material, full, extra=()):
    gpu, weights, study, net, proc, revision = lexical.init_model(model)
    selection = lexical.ROOT / model / "selection.json"
    chosen = json.loads(selection.read_text())["window"]
    depth = len(study.reader.layers)
    conditions = interventions(chosen, depth, full)
    conditions.update(extra)
    folder = out / model
    folder.mkdir(exist_ok=True)
    runtime = folder / "runtime.json"
    variables = dict(gpu=gpu, weights=weights, revision=revision, host=platform.node(),
        seed=2321214 if model == "omni" else 2331214, torch=torch.__version__,
        transformers=lexical.p.transformers.__version__, code=lexical.p.sha(Path(__file__)),
        design=lexical.p.sha(out / "PLAN.md"), selection=lexical.p.sha(selection),
        manifest=lexical.p.sha(material / "manifest.json"), chosen=chosen, depth=depth,
        conditions={k: [p, sorted(c)] for k, (p, c) in conditions.items()})
    if runtime.exists():
        stored = json.loads(runtime.read_text())
        assert {k: v for k, v in stored.items() if k != "gpu"} == {
            k: v for k, v in json.loads(json.dumps(variables)).items() if k != "gpu"}
    else:
        lexical.support.write(runtime, variables)
    for i, (batch, meta) in enumerate(lexical.shared.task_pairs(material, "single")):
        target = folder / f"{i:02}.json"
        if target.exists():
            continue
        start = time.monotonic()
        result = run_trials(model, study, net, proc, batch, meta, chosen, conditions)
        temporary = target.with_suffix(".tmp")
        lexical.support.write(temporary, result)
        os.replace(temporary, target)
        print(model, i, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", choices=("omni", "voxtral", "qwen2_audio", "audio_flamingo3"))
    args = cli.parse_args()
    main(args.model, ROOT, lexical.p.MATERIAL, full=True)
