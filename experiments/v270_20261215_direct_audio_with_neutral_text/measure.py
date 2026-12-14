"""Change the last token's direct audio while keeping the prompt available."""
import importlib.util
import itertools
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parent = next(ROOT.parent.glob("v261_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("native_handoff", parent)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class DirectWithText(native.Handoff):
    choices = None

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        normal, extra = super().attention(module, q, k, v, mask, *args, **kwargs)
        if self.choices is None or module not in self.index:
            return normal, extra
        layer = self.index[module]
        audio, text = self.choices
        kd, vd = k, v
        if audio is not None:
            kd = native.routes.transplant(kd, self.audio, audio[layer][3])
            vd = native.routes.transplant(vd, self.audio, audio[layer][4])
        if text is not None:
            kd = native.routes.transplant(kd, self.text, text[layer][1])
            vd = native.routes.transplant(vd, self.text, text[layer][2])
        swapped, _ = self.sdpa(module, q, kd, vd, mask, *args, **kwargs)
        normal[:, -1] = swapped[:, -1]
        return normal, extra


def trials(study, groups, meta, _mode):
    route = DirectWithText(study)
    rows = []
    positions = native.torch.arange(len(groups["X"][0]["mask"]), device="cuda")
    mask = groups["X"][0]["mask"].cuda()
    route.text = positions[(positions > positions[mask][0]) & ~mask & (positions < len(mask)-1)]
    tokenizer = study.runner.proc.tokenizer

    def record(tag, branch="X", mode="route"):
        result = route.run(groups[branch], mode)
        rows.extend(native.base.result_rows(*result[:2], meta, tag, -1, tokenizer.decode))
        return result

    with route.installed():
        clean = {k: record(k, k, "capture") for k in ("X", "Y", "Z")}
        route.clean = clean["X"][2]
        for audio, text in itertools.product(("X", "Y", "Z"), repeat=2):
            route.choices = (clean[audio][2], clean[text][2])
            result = record(f"read_{audio}_{text}")
            if audio == text == "X":
                native.base.compare(clean["X"], result, 0.)
    return rows


if __name__ == "__main__":
    entry = ROOT / "entry.json"
    if not entry.exists():
        native.support.write(entry, dict(code_sha=native.support.path_sha(Path(__file__)),
                                        plan_sha=native.support.path_sha(ROOT / "PLAN.md")))
    original_prepare = native.exp.audio.prepare

    def prepare(study, root, rows, levels):
        cases, meta = original_prepare(study, root, rows, levels)
        # v261 selects four groups using fixed keys. Supply Z directly to the trial runner.
        native.current_neutral = cases[0]
        return cases, meta

    def run_trials(study, cases, meta, mode):
        return trials(study, dict(cases, Z=native.current_neutral), meta, mode)

    native.exp.audio.prepare = prepare
    native.trials = run_trials
    native.main(ROOT, "direct_with_neutral")
