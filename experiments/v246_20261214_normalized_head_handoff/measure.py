"""Complement v234 and v237 with unchanged thresholds and heldout tasks."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent


def load(version, name):
    path = next(ROOT.parent.glob(version + "_*")) / "measure.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


heads = load("v234", "registered_heads")
p, routes, base, support, shared = heads.p, heads.routes, heads.base, heads.support, heads.shared


def selected_arms(model, labels, window, nh):
    rng = random.Random(2461214)
    all_heads = {j: list(range(nh)) for j in window}
    arms = {"none": {}, "window": all_heads}
    for fraction in (1/32, 1/16, 1/8):
        count = max(1, round(fraction * len(window) * nh))
        selected = defaultdict(list)
        for item in labels[:count]:
            j, h = map(int, item.split("-"))
            selected[j].append(h)
        name = f"top_{count}"
        arms[name] = dict(selected)
        for i in range(4):
            arms[f"random_{count}_{i}"] = {j: rng.sample([h for h in all_heads[j] if h not in ids], len(ids))
                                          for j, ids in sorted(selected.items())}
    return arms


@torch.inference_mode()
def run(model):
    phase, _ = p.phase_one(model)
    gpu, weights, study, net, proc, revision = p.init_model(model)
    route = heads.Heads(study)
    source = heads.ROOT / model / "selection.json"
    ranked = json.loads(source.read_text())["ranking"]
    window_file = p.ROOT / model / "selection.json"
    window = json.loads(window_file.read_text())["window"]
    n_heads = (study.reader.config if model == "omni" else net.config.text_config).num_attention_heads
    arms = selected_arms(model, ranked, window, n_heads)
    downstream = range(phase[0], len(route.index))
    dest = ROOT / "heads" / model
    dest.mkdir(parents=True)
    results = dest / "heldout"
    results.mkdir()
    support.write(dest/"runtime.json", dict(gpu=gpu, weights=weights, revision=revision, model_seed=2321214 if model=="omni" else 2331214,
        seed=2461214, code=p.p.sha(Path(__file__)), plan=p.p.sha(ROOT/"PLAN.md"), rank_sha=p.p.sha(source),
        window_sha=p.p.sha(window_file), arms=arms, total_heads=n_heads*len(window), window=window,
        transformer=p.p.transformers.__version__, torch=torch.__version__, manifest=p.p.sha(p.p.MATERIAL/"manifest.json")))
    routes.MID = set(phase)
    for index, (batch, meta) in enumerate(shared.task_pairs(p.p.MATERIAL, "single")):
        out, checks = [], []
        start = time.monotonic()
        for x, y, subset, _ in p.prepare(model, study, net, proc, batch, meta):
            with route.installed():
                def record(arm, result):
                    out.extend(dict(r, arm=arm) for r in shared.v226.row_output(result, subset, proc.tokenizer))
                route.clean_text = {}
                X = route.run(x, "capture")
                route.text_bank = route.clean_text
                route.clean_text = {}
                Y = route.run(y, "capture")
                route.window = ()
                route.text = routes.query_indices(x[0]["mask"])["after_audio"]
                record("X", X)
                record("Y", Y)
                record("relay", route.run(x, "route", X[2], Y[2], "after_audio"))
                route.window, route.restore = downstream, True
                for name, chosen in arms.items():
                    route.heads = chosen
                    score = route.run(x, "route", X[2], Y[2], "after_audio")
                    if name == "none":
                        checks.append(base.compare(X, score, 0.))
                    record(name, score)
        support.write(results/f"{index:02}.json", dict(rows=out, checks=checks))
        print(model, index, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    job, model = sys.argv[1:]
    if job == "heads":
        run(model)
    else:
        assert job == "qm" and model in {"omni", "qwen2_audio"}
        qm = load("v237", "partition_handoff")
        qm.ROOT = ROOT / "qm"
        qm.ROOT.mkdir(exist_ok=True)
        plan = qm.ROOT / "PLAN.md"
        if not plan.exists():
            plan.write_bytes((ROOT / "PLAN.md").read_bytes())
        qm.main(model)
