"""Trace and transplant the final prompt position in frozen v203 forwards."""
import importlib.util
import json
from pathlib import Path
import platform
import time
import torch

ROOT = Path(__file__).resolve().parent
V203 = next(ROOT.parent.glob("v203_*"))
spec = importlib.util.spec_from_file_location("pitch_routes_v203", V203 / "measure.py")
routes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(routes)
base = routes.parent
support = base.v182
PATCH_LAYERS = (18, 23, 28, 34, 35)


class AnswerTrace:
    def __init__(self, reader):
        self.reader = reader
        self.saved = {}
        self.patch = None
        self.handles = [layer.register_forward_hook(self.hook(i))
                        for i, layer in enumerate(reader.layers)]

    def hook(self, index):
        def capture(module, args, result):
            state = result[0] if isinstance(result, tuple) else result
            if self.patch is not None and index == self.patch[0]:
                state = state.clone()
                state[:, -1] = self.patch[1]
                result = (state, *result[1:]) if isinstance(result, tuple) else state
            self.saved[index] = state[:, -1].clone()
            return result
        return capture

    def states(self):
        return torch.stack([self.saved[i] for i in range(len(self.reader.layers))])

    def close(self):
        for handle in self.handles:
            handle.remove()


def trace_readout(study, states):
    return torch.nn.functional.linear(study.reader.norm(states).float(), study.weight[study.ids])


@torch.no_grad()
def main():
    gpu = support.ensure_gpu_idle()
    model = json.loads((base.ROOT / "runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {x.name: support.path_sha(x) for x in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    torch.manual_seed(2111214)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    route = routes.Routes(study)
    trace = AnswerTrace(study.reader)
    audit = json.loads((base.ROOT / "audit.json").read_text())
    clean_rows = {(r["source"], r["order"], r["mapping"], r["donor"]): r
                  for r in base.load_jsonl(base.ROOT / "clean.jsonl")}
    dest = ROOT / "results"
    dest.mkdir()
    support.write(ROOT / "runtime.json", dict(gpu=gpu, host=platform.node(), seed=2111214,
                  model=model, code=support.path_sha(Path(__file__)),
                  plan=support.path_sha(ROOT / "PLAN.md"), layers=PATCH_LAYERS,
                  input_audit_sha=support.path_sha(base.ROOT / "audit.json")))
    decode = study.runner.proc.tokenizer.decode
    try:
        with route.installed():
            for batch in range(32):
                started = time.monotonic()
                path = base.ROOT / "inputs" / f"{batch:03}.pt"
                assert support.path_sha(path) == audit["test"][batch]["input_sha"]
                inputs = torch.load(path, map_location="cpu", weights_only=True)
                groups, meta = inputs["groups"], inputs["metadata"]
                logits, states, checks, rows = {}, {}, {}, []
                for world in ("X", "Y"):
                    logits[world] = route.run(groups[world], "capture")
                    states[world] = trace.states()
                    expected = routes.candidate([clean_rows[m["source"], m["order"], m["mapping"], world] for m in meta])
                    checks[world] = base.compare(expected, logits[world], 0.)
                ref = json.loads((V203 / "results" / f"{batch:03}.json").read_text())
                for arm in ("answer", "after_audio"):
                    logits[arm] = route.run(groups["X"], "route", logits["X"][2], logits["Y"][2], arm)
                    states[arm] = trace.states()
                    expected = routes.candidate([r for r in ref["rows"] if r["arm"] == arm and r["donor"] == "Y"])
                    checks[arm] = base.compare(expected, logits[arm], 0.)
                logits["lens"] = {k: trace_readout(study, v).cpu().tolist() for k, v in states.items()}
                delta = (states["Y"].float() - states["X"].float())
                state_metrics = {}
                for arm in ("answer", "after_audio"):
                    change = states[arm].float() - states["X"].float()
                    state_metrics[arm] = dict(
                        dot=(change * delta).sum(-1).cpu().tolist(),
                        norm=change.norm(dim=-1).cpu().tolist(),
                        ref_norm=delta.norm(dim=-1).cpu().tolist())
                trace.patch = (23, states["X"][23])
                checks["self_patch"] = base.compare(logits["X"], route.run(groups["X"], "route", logits["X"][2]), 0.)
                for arm in ("Y", "answer"):
                    for layer in PATCH_LAYERS:
                        trace.patch = (layer, states[arm][layer])
                        out = route.run(groups["X"], "route", logits["X"][2])
                        if layer == 35:
                            checks[f"{arm}_endpoint"] = base.compare(logits[arm], out, 0.)
                        rows.extend(dict(r, layer=layer) for r in
                                    base.result_rows(*out[:2], meta, arm, -1, decode))
                trace.patch = None
                support.write(dest / f"{batch:03}.json", dict(
                    meta=meta, checks=checks, lens=logits["lens"], states=state_metrics, patches=rows))
                print("verified batch", batch, round(time.monotonic() - started, 2), flush=True)
    finally:
        trace.close()


if __name__ == "__main__":
    main()
