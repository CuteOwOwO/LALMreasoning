"""Localize the effect of query updates across the two handoff layers."""
import importlib.util
import itertools
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parent_path = next(ROOT.parent.glob("v261_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("native_handoff", parent_path)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
FACTORS = {
    "0": (0, 0, 0),
    "K": (0, 1, 0),
    "V": (0, 0, 1),
    "KV": (0, 1, 1),
}


class LayerSpecific(native.Handoff):
    select = None

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        layer = self.index.get(module)
        self.settings = None
        self.clean_query = None
        if self.select is not None and layer in (26, 27):
            first, second, clamped = self.select
            factor = first if layer == 26 else second
            self.settings = (self.reverse, {layer}, FACTORS[factor], False)
            if layer == 27 and clamped:
                self.clean_query = self.clean
        return super().attention(module, q, k, v, mask, *args, **kwargs)


def trials(study, groups, metadata, _mode):
    route = LayerSpecific(study)
    route.text = native.routes.query_indices(groups["X"][0]["mask"])["after_audio"]
    rows = []

    def record(arm, branch="X", mode="route"):
        result = route.run(groups[branch], mode)
        rows.extend(native.base.result_rows(*result[:2], metadata, arm, -1, study.runner.proc.tokenizer.decode))
        return result

    with route.installed():
        clean = record("X", mode="capture")
        reverse = record("Y", "Y", "capture")
        route.clean, route.reverse = clean[2], reverse[2]
        for first, second, clamped in itertools.product(FACTORS, FACTORS, (0, 1)):
            route.select = (first, second, clamped)
            result = record(f"stage_{first}_{second}_{clamped}")
            if first == second == "0":
                native.base.compare(clean, result, 0.)
    return rows


if __name__ == "__main__":
    entry = ROOT / "entry.json"
    if not entry.exists():
        native.support.write(entry, dict(code_sha=native.support.path_sha(Path(__file__)),
                                        plan_sha=native.support.path_sha(ROOT / "PLAN.md")))
    native.trials = trials
    native.main(ROOT, "query_update")
