"""Test audio-conditioned text reads at the last prompt token."""
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
repo = ROOT.parent
spec = importlib.util.spec_from_file_location("handoff_parent", next(repo.glob("v214_*")) / "measure.py")
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)
routes, base, support = exp.routes, exp.base, exp.support


class Handoff(routes.Routes):
    """Save and selectively substitute same-layer attention tensors."""

    settings = None
    clean_query = None
    audio_interval = ()

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        if module not in self.index:
            return self.sdpa(module, q, k, v, mask, *args, **kwargs)
        layer = self.index[module]
        assert layer not in self.seen
        self.seen.add(layer)
        if self.mode == "capture":
            self.saved[layer] = (
                q[:, :, -1:].clone(),
                k.index_select(2, self.text),
                v.index_select(2, self.text),
                k.index_select(2, self.audio),
                v.index_select(2, self.audio),
            )
            return self.sdpa(module, q, k, v, mask, *args, **kwargs)
        clean = self.clean[layer]
        readable_k, readable_v = k, v
        if self.mode in ("encode", "routed"):
            readable_k = routes.transplant(k, self.audio, clean[3])
            readable_v = routes.transplant(v, self.audio, clean[4])
        current_kv = (readable_k.index_select(2, self.text), readable_v.index_select(2, self.text))
        if self.mode == "encode":
            self.saved[layer] = current_kv
        result, extra = self.sdpa(module, q, readable_k, readable_v, mask, *args, **kwargs)
        if self.mode == "encode" and layer in self.audio_interval:
            donor = self.reverse[layer]
            contrary_k = routes.transplant(k, self.audio, donor[3])
            contrary_v = routes.transplant(v, self.audio, donor[4])
            altered, _ = self.sdpa(module, q, contrary_k, contrary_v, mask, *args, **kwargs)
            result.index_copy_(1, self.text, altered.index_select(1, self.text))
        if self.settings is not None:
            bank, window, flags, screening = self.settings
            if layer in window or screening:
                if self.mode == "encode" and layer in window:
                    selected = current_kv
                elif self.mode == "encode":
                    selected = clean[1:3]
                else:
                    selected = bank[layer][1:3]
                patch_k = routes.transplant(readable_k, self.text, selected[0]) if flags[1] else readable_k
                patch_v = routes.transplant(readable_v, self.text, selected[1]) if flags[2] else readable_v
                patch_q = q
                if flags[0] or self.clean_query is not None:
                    patch_q = q.clone()
                    q_bank = bank if flags[0] else self.clean_query
                    patch_q[:, :, -1:] = q_bank[layer][0]
                altered, _ = self.sdpa(module, patch_q, patch_k, patch_v, mask, *args, **kwargs)
                result[:, -1] = altered[:, -1]
        return result, extra


def trials(study, groups, meta, mode):
    model = Handoff(study)
    records = []
    token = study.runner.proc.tokenizer

    def record(name, branch="X", run_mode="route"):
        result = model.run(groups[branch], run_mode)
        records.extend(base.result_rows(*result[:2], meta, name, -1, token.decode))
        return result

    with model.installed():
        model.text = routes.query_indices(groups["X"][0]["mask"])["after_audio"]
        x = record("X", run_mode="capture")
        y = record("Y", "Y", "capture")
        model.clean, model.reverse = x[2], y[2]
        windows = {str(k): {k, k + 1} for k in (24, 26, 28)}
        if mode == "native":
            controls = [("X", x), ("Y", y), ("C", record("C", "C", "capture"))]
            for name, donor in controls:
                for label, window in dict(windows, all=set(range(36))).items():
                    model.settings = (donor[2], window, (0, 1, 1), False)
                    result = record(f"donor_{name}_{label}")
                    if name == "X":
                        base.compare(x, result, 0.)
            model.settings = None
            model.audio_interval = range(19, 24)
            record("v214_relay", run_mode="encode")
            model.settings = (None, windows["26"], (0, 1, 1), True)
            record("v214_restore", run_mode="encode")
        elif mode == "timing":
            for start in (14, 16, 17, 18, 19, 20, 21, 22, 24):
                model.audio_interval = range(start, start + 5)
                model.settings = None
                record(f"inject_{start}_all", run_mode="encode")
                for read in range(max(20, start + 1), 35):
                    model.settings = (None, {read, read + 1}, (0, 1, 1), True)
                    record(f"inject_{start}_{read}", run_mode="encode")
            model.audio_interval = ()
            model.settings = (None, set(), (0, 1, 1), True)
            base.compare(x, record("sham", run_mode="encode"), 0.)
        elif mode == "qkv":
            for label in ("26", "28"):
                for bits in itertools.product((0, 1), repeat=3):
                    for clean_q_override in ((False, True) if bits[0] == 0 else (False,)):
                        # Compare clamped clean queries with naturally updated recipient queries.
                        model.settings = (y[2], windows[label], bits, False)
                        model.clean_query = x[2] if clean_q_override else None
                        bitstamp = "".join(map(str, bits))
                        suffix = "_clamp_xq" if clean_q_override else ""
                        res = record(f"qkv_{label}_{bitstamp}{suffix}")
                        if bits == (0, 0, 0):
                            base.compare(x, res, 0.)
        else:
            raise ValueError(mode)
    return records


@torch.no_grad()
def main(output, mode):
    gpu = support.ensure_gpu_idle()
    model = json.loads((base.ROOT / "runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {p.name: support.path_sha(p) for p in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    seed = 2611215
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    material = next(repo.glob("v209_*"))
    manifest = material / "manifest.json"
    sources = json.loads(manifest.read_text())["items"]
    dest = output / "results"
    dest.mkdir(exist_ok=True)
    runtime = output / "runtime.json"
    if not runtime.exists():
        support.write(runtime, dict(model=model, host=platform.node(), gpu=gpu, seed=seed,
            torch=torch.__version__, python=platform.python_version(),
            input_manifest_sha=support.path_sha(manifest), design_sha=support.path_sha(output / "README.md"),
            code_sha=support.path_sha(Path(__file__)), mode=mode))
    for i in range(0, len(sources), 2):
        dest_file = dest / f"{i//2:03}.json"
        if dest_file.exists():
            continue
        start = time.monotonic()
        targets, meta = exp.audio.prepare(study, material, sources[i:i+2], [0, 500, -500, 250])
        groups = {key: targets[level] for key, level in (("X", 500), ("Y", -500), ("C", 250))}
        support.write(dest_file, dict(rows=trials(study, groups, meta, mode)))
        print(i//2, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
