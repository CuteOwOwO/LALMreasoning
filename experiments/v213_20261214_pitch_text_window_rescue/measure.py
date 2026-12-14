"""Remove or restore the same late text-to-answer connections."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
parent_path = next(ROOT.parent.glob("v212_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("text_handoff_v212", parent_path)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
base, support = parent.base, parent.support
LATE_LAYERS = set(range(19, 36))
WINDOWS = {"window": set(range(24, 28)), **{str(j): {j} for j in range(24, 28)}}


@torch.no_grad()
def main():
    idle = support.ensure_gpu_idle()
    model = json.loads((base.ROOT / "runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {p.name: support.path_sha(p) for p in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    torch.manual_seed(2131214)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    route = parent.TextHandoff(study)
    tokenizer = study.runner.proc.tokenizer
    dest = ROOT / "results"
    resume = "--resume" in sys.argv
    dest.mkdir(exist_ok=resume)
    heldout, _ = parent.heldout.sources()
    audit_path = base.ROOT / "audit.json"
    audit = json.loads(audit_path.read_text())
    support.write(ROOT / ("runtime_resume.json" if resume else "runtime.json"), dict(gpu=idle, host=platform.node(), seed=2131214,
                  model=model, code=support.path_sha(Path(__file__)), parent_sha=support.path_sha(parent_path),
                  plan=support.path_sha(ROOT / "PLAN.md"), input_audit_sha=support.path_sha(audit_path),
                  heldout_source=heldout))
    for split, n in (("dev", 8), ("heldout", 16)):
        for batch in range(n):
            if resume and (dest / f"{split}-{batch:03}.json").exists():
                continue
            stamp = time.monotonic()
            if split == "dev":
                path = base.ROOT / "inputs" / f"{batch:03}.pt"
                assert support.path_sha(path) == audit["test"][batch]["input_sha"]
                data = torch.load(path, weights_only=True, map_location="cpu")
            else:
                data = base.prepare(study, heldout[2*batch:2*batch+2])
            with route.installed():
                groups, meta = data["groups"], data["metadata"]
                route.clean_text = {}
                x = route.run(groups["X"], "capture")
                route.text_bank = route.clean_text
                route.clean_text = {}
                y = route.run(groups["Y"], "capture")
                route.text = parent.routes.query_indices(groups["X"][0]["mask"])["after_audio"]
                interventions = {"relay": set(), "full": LATE_LAYERS}
                for label, layers in WINDOWS.items():
                    interventions[f"remove_{label}"] = layers
                    interventions[f"restore_{label}"] = LATE_LAYERS - layers
                records = []
                for name, result in (("X", x), ("Y", y)):
                    records += base.result_rows(*result[:2], meta, name, -1, tokenizer.decode)
                for label, window in interventions.items():
                    route.window = window
                    result = route.run(groups["X"], "route", x[2], y[2], "after_audio")
                    if label == "full":
                        check = base.compare(x, result, 0.)
                    records += base.result_rows(*result[:2], meta, label, -1, tokenizer.decode)
                route.window = ()
                support.write(dest / f"{split}-{batch:03}.json", dict(rows=records, checks={"full": check}))
                print(split, batch, round(time.monotonic() - stamp, 2), flush=True)

if __name__ == "__main__":
    main()
