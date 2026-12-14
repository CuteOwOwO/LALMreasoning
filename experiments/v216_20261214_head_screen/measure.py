"""Replace the incoming text used by individual answer query heads."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
path = next(ROOT.parent.glob("v212_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("head_routes_parent", path)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
base, support, routes = p.base, p.support, p.routes
ALL = frozenset(range(19, 36))
STUDY_LAYERS = (26, 27)


class HeadRoutes(p.TextHandoff):
    heads = {}
    restore = False

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        j = self.index.get(module)
        if self.mode != "route" or j not in self.window:
            return super().attention(module, q, k, v, mask, *args, **kwargs)
        # Parent route is called explicitly to preserve the natural final queries.
        result, extra = routes.Routes.attention(self, module, q, k, v, mask, *args, **kwargs)
        current = [routes.transplant(x, self.audio, y) for x,y in zip((k,v), self.x[j], strict=True)]
        clean = self.text_bank[j]
        replaced = [routes.transplant(x,self.text,y.index_select(2,self.text)) for x,y in zip(current,clean,strict=True)]
        alt, _ = self.sdpa(module, q, *replaced, mask, *args, **kwargs)
        indices = self.heads.get(j, ())
        if self.restore:
            alt[:, -1, indices, :] = result[:, -1, indices, :]
            result[:, -1] = alt[:, -1]
        else:
            result[:, -1, indices, :] = alt[:, -1, indices, :]
        return result, extra


def arm_table(split, selection, nh):
    controls = {"relay": ("restore", {j: list(range(nh)) for j in ALL}),
                "none": ("restore", {}),
                "both": ("restore", {j: list(range(nh)) for j in STUDY_LAYERS})}
    if split == "dev":
        selections = {f"{j}-{h}": [(j,h)] for j in STUDY_LAYERS for h in range(nh)}
    else:
        chosen = [tuple(entry) for entry in selection["ranked"][:4]]
        deselected = [tuple(entry) for entry in selection["ranked"] if tuple(entry) not in chosen]
        selections = {}
        for n in (2,4):
            selected = chosen[:n]
            matched = []
            for j,h in selected:
                candidates = [a for a in deselected if a[0] == j and a not in matched]
                matched.append(candidates[-1])
            selections[f"top{n}"] = selected
            selections[f"matched{n}"] = matched
    for label, indices in selections.items():
        index_map = defaultdict(list)
        for j,h in indices:
            index_map[j].append(h)
        for mode in ("restore", "remove"):
            controls[f"{mode}_{label}"] = (mode, dict(index_map))
    return controls


@torch.no_grad()
def main(split, result_root):
    gpu = support.ensure_gpu_idle()
    model = json.loads((base.ROOT / "runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {p.name: support.path_sha(p) for p in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    seed = 2161214 if split == "dev" else 2171214
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    route = HeadRoutes(study)
    nh = study.reader.config.num_attention_heads
    selection = json.loads((ROOT/"summary.json").read_text()) if split == "heldout" else None
    tab = arm_table(split, selection, nh)
    else_material = p.heldout.sources()[0] if split == "heldout" else None
    audit = base.ROOT / "audit.json"
    dest = result_root / "results"
    dest.mkdir()
    support.write(result_root / "runtime.json", dict(gpu=gpu, seed=seed, host=platform.node(),
        code=support.path_sha(Path(__file__)), parent=support.path_sha(path),
        plan=support.path_sha(result_root/"PLAN.md"), model=model, input_audit_sha=support.path_sha(audit),
        candidate_sha=support.path_sha(ROOT/"summary.json") if selection else None,
        arms=tab, nh=nh, sources=else_material))
    audit = json.loads(audit.read_text())
    for batch in range(16):
        start = time.monotonic()
        if split == "dev":
            file = base.ROOT / "inputs" / f"{batch:03}.pt"
            assert support.path_sha(file) == audit["test"][batch]["input_sha"]
            data = torch.load(file, weights_only=True, map_location="cpu")
        else:
            data = base.prepare(study, else_material[batch*2:batch*2+2])
        groups, meta = data["groups"], data["metadata"]
        decode = study.runner.proc.tokenizer.decode
        with route.installed():
            route.window = ()
            route.clean_text = {}
            x = route.run(groups["X"], "capture")
            route.text_bank = route.clean_text
            route.clean_text = {}
            y = route.run(groups["Y"], "capture")
            route.text = routes.query_indices(groups["X"][0]["mask"])["after_audio"]
            checks, rows = {}, []
            for name, result in (("X", x), ("Y", y)):
                rows += base.result_rows(*result[:2], meta, name, -1, decode)
            usual = route.run(groups["X"], "route", x[2], y[2], "after_audio")
            for name, (mode, indices) in tab.items():
                route.heads = indices
                route.restore = mode == "restore"
                route.window = ALL if route.restore else set(indices)
                actual = route.run(groups["X"], "route", x[2], y[2], "after_audio")
                if name == "none":
                    checks[name] = base.compare(x, actual, 0.)
                if name == "relay":
                    checks[name] = base.compare(usual, actual, 0.)
                rows += base.result_rows(*actual[:2], meta, name, -1, decode)
            support.write(dest / f"{batch:03}.json", dict(rows=rows, checks=checks))
        print(batch, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT)
