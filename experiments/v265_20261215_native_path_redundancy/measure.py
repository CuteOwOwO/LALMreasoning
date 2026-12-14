"""Measure direct acoustic influence with and without text mediation."""
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
parent_path = next(ROOT.parent.glob("v261_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("native_handoff", parent_path)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class PathMask(native.Handoff):
    intervention = None

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        normal, extra = super().attention(module, q, k, v, mask, *args, **kwargs)
        if self.intervention is None or module not in self.index:
            return normal, extra
        audio_off, text_off, donor, windows = self.intervention
        layer = self.index[module]
        if layer not in windows:
            return normal, extra
        blocked = torch.ones(k.shape[-2], dtype=torch.bool, device=k.device)
        if audio_off:
            blocked[self.audio] = False
        if text_off:
            blocked[self.text] = False
        assert blocked[-1]
        current_k, current_v = k, v
        if donor is not None:
            current_k = native.routes.transplant(k, self.audio, donor[layer][3])
            current_v = native.routes.transplant(v, self.audio, donor[layer][4])
        # The final position has no following tokens or padding in these batches.
        assert mask is None or not torch.any(mask[:, :, -1] < 0)
        kwargs = dict(kwargs, is_causal=False)
        altered, _ = self.sdpa(module, q[:, :, -1:], current_k, current_v, blocked.reshape(1,1,1,-1),
                               *args, **kwargs)
        normal[:, -1:] = altered
        return normal, extra


def trials(study, groups, meta, _mode):
    model = PathMask(study)
    records = []
    def record(name, branch="X", capture=False):
        out = model.run(groups[branch], "capture" if capture else "route")
        records.extend(native.base.result_rows(*out[:2], meta, name, -1, study.runner.proc.tokenizer.decode))
        return out

    with model.installed():
        mask = groups["X"][0]["mask"].cuda()
        positions = torch.arange(len(mask), device="cuda")
        model.text = positions[(positions > positions[mask][0]) & ~mask & (positions < len(mask)-1)]
        x = record("X", capture=True)
        y = record("Y", "Y", capture=True)
        all_layers = set(model.index.values())
        model.clean, model.reverse = x[2], y[2]
        model.intervention = (False, False, x[2], all_layers)
        record("sham")
        for audio, text in itertools.product((False, True), repeat=2):
            model.intervention = (audio, text, None, all_layers)
            record(f"mask_{int(audio)}_{int(text)}")
        for text in (False, True):
            for donor, tag in ((x[2], "X"), (y[2], "Y")):
                model.intervention = (False, text, donor, all_layers)
                record(f"direct_{tag}_{int(text)}")
        for start in (24, 26, 28):
            model.intervention = (False, True, None, {start, start+1})
            record(f"mask_window_{start}")
    return records


if __name__ == "__main__":
    native.trials = trials
    native.main(ROOT, "paths")
