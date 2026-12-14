"""Apply the prespecified native text handoff to new speakers."""
import importlib.util
import json
from pathlib import Path
import platform
import time

import torch

ROOT = Path(__file__).resolve().parent
parent = next(ROOT.parent.glob("v261_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("native_handoff", parent)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


@torch.no_grad()
def main():
    support, base = native.support, native.base
    gpu = support.ensure_gpu_idle()
    model = json.loads((base.ROOT / "runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {file.name: support.path_sha(file) for file in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    manifest = ROOT / "manifest.json"
    sources = json.loads(manifest.read_text())["items"]
    speakers = {row["speaker"] for row in sources}
    assert len(sources) == len(speakers) == 32
    for version in ("v208", "v209"):
        path = next(ROOT.parent.glob(f"{version}_*")) / "manifest.json"
        previous = {row["speaker"] for row in json.loads(path.read_text())["items"]}
        assert speakers.isdisjoint(previous)
    seed = 2611215
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    runtime = ROOT / "runtime.json"
    if not runtime.exists():
        support.write(runtime, dict(model=model, gpu=gpu, seed=seed, host=platform.node(),
            torch=torch.__version__, python=platform.python_version(),
            manifest_sha=support.path_sha(manifest), design_sha=support.path_sha(ROOT / "PLAN.md"),
            entry_sha=support.path_sha(Path(__file__)), shared_code_sha=support.path_sha(parent)))
    for i in range(0, len(sources), 2):
        file = dest / f"{i//2:03}.json"
        if file.exists():
            continue
        start = time.monotonic()
        cases, meta = native.exp.audio.prepare(study, ROOT, sources[i:i+2], [0, 500, -500, 250])
        groups = {key: cases[level] for key, level in (("X", 500), ("Y", -500), ("C", 250))}
        support.write(file, dict(rows=native.trials(study, groups, meta, "native")))
        print(i//2, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    main()
