"""Test when patched prompt text affects the final input position."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import torch

ROOT = Path(__file__).resolve().parent


def load_module(version, name):
    path = next(ROOT.parent.glob(f"{version}_*")) / "measure.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


trace = load_module("v211", "answer_state")
span_helper = load_module("v205", "prompt_positions")
heldout = load_module("v196", "heldout_pitch")
routes, base, support = trace.routes, trace.base, trace.support
WINDOWS = {
    "early": ("after_audio", range(24, 28)),
    "middle": ("after_audio", range(28, 32)),
    "late": ("after_audio", range(32, 36)),
    "full": ("after_audio", range(19, 36)),
    "question": ("question", range(24, 36)),
    "mapping": ("mapping", range(24, 36)),
    "qm": ("qm", range(24, 36)),
}


class TextHandoff(routes.Routes):
    window = ()
    text = None

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        if self.mode == "capture" and module in self.index:
            j = self.index[module]
            self.clean_text[j] = (k[:, :, :-1].clone(), v[:, :, :-1].clone())
        if self.mode != "route" or module not in self.index or self.index[module] not in self.window:
            return super().attention(module, q, k, v, mask, *args, **kwargs)
        result, extra = super().attention(module, q, k, v, mask, *args, **kwargs)
        j = self.index[module]
        current = [routes.transplant(x, self.audio, y) for x, y in zip((k, v), self.x[j])]
        clean = self.text_bank[j]
        replaced = [routes.transplant(x, self.text, y.index_select(2, self.text)) for x, y in zip(current, clean)]
        alternate, _ = self.sdpa(module, q, *replaced, mask, *args, **kwargs)
        result[:, -1] = alternate[:, -1]
        return result, extra


@torch.no_grad()
def main():
    idle = support.ensure_gpu_idle()
    model = json.loads((base.ROOT / "runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {p.name: support.path_sha(p) for p in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    torch.manual_seed(2121214)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    route = TextHandoff(study)
    tokenizer = study.runner.proc.tokenizer
    dest = ROOT / "results"
    resume = "--resume" in sys.argv
    dest.mkdir(exist_ok=resume)
    heldout_items, _ = heldout.sources()
    audit_path = base.ROOT / "audit.json"
    audit = json.loads(audit_path.read_text())
    support.write(ROOT / ("runtime_resume.json" if resume else "runtime.json"), dict(gpu=idle, host=platform.node(), seed=2121214,
                  model=model, code=support.path_sha(Path(__file__)),
                  plan=support.path_sha(ROOT / "PLAN.md"), input_audit_sha=support.path_sha(audit_path),
                  heldout_source=heldout_items))
    for split, n in (("dev", 32), ("heldout", 16)):
        for batch in range(n):
            if resume and (dest / f"{split}-{batch:03}.json").exists():
                continue
            started = time.monotonic()
            if split == "dev":
                path = base.ROOT / "inputs" / f"{batch:03}.pt"
                assert support.path_sha(path) == audit["test"][batch]["input_sha"]
                data = torch.load(path, weights_only=True, map_location="cpu")
            else:
                data = base.prepare(study, heldout_items[2*batch:2*batch+2])
                for item in heldout_items[2*batch:2*batch+2]:
                    support.load_waves(item)
            with route.installed():
                groups, metas = data["groups"], data["metadata"]
                route.clean_text = {}
                x = route.run(groups["X"], "capture")
                route.text_bank = route.clean_text
                route.clean_text = {}
                y = route.run(groups["Y"], "capture")
                spans = [span_helper.positions(x_in, m["mapping"], tokenizer) for x_in, m in zip(groups["X"], metas)]
                assert all(s == spans[0] for s in spans)
                indices = {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in spans[0].items()}
                indices["qm"] = torch.cat((indices["question"], indices["mapping"]))
                indices["after_audio"] = routes.query_indices(groups["X"][0]["mask"])["after_audio"]
                rows, checks = [], {}
                for name, out in (("X", x), ("Y", y),
                                  ("relay", route.run(groups["X"], "route", x[2], y[2], "after_audio"))):
                    rows += base.result_rows(*out[:2], metas, name, -1, tokenizer.decode)
                for label, (span, window) in WINDOWS.items():
                    route.window = window
                    route.text = indices[span]
                    out = route.run(groups["X"], "route", x[2], y[2], "after_audio")
                    rows += base.result_rows(*out[:2], metas, label, -1, tokenizer.decode)
                    placebo = route.run(groups["X"], "route", x[2])
                    checks[label] = base.compare(x, placebo, 0.)
                    if label == "full":
                        checks["full_end"] = base.compare(x, out, 0.)
                route.window = ()
                support.write(dest / f"{split}-{batch:03}.json", dict(rows=rows, checks=checks))
                print(split, batch, round(time.monotonic() - started, 2), flush=True)

if __name__ == "__main__":
    main()
