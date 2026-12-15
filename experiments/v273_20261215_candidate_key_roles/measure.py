"""Split clean-donor keys and values by which transcript they describe."""
import importlib.util
import itertools
import json
import os
from pathlib import Path
import platform
import re
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
parent_path = next(ROOT.parent.glob("v271_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("matched_query_parent", parent_path)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
native, lexical = parent.native, parent.lexical
MATERIAL = lexical.p.MATERIAL


def regions(tokenizer, item, row):
    first = int(item["mask"].nonzero()[-1]) + 1
    ids = item["ids"][first:-1].tolist()
    text = tokenizer.decode(ids, skip_special_tokens=False)
    a = re.search(r"\bA\s*:", text)
    b = re.search(r"\bB\s*:", text[a.end():])
    opt_b = a.end()+b.start()
    end = text.index("Answer with A or B.",opt_b)
    offsets = [len(tokenizer.decode(ids[:i], skip_special_tokens=False)) for i in range(len(ids)+1)]
    assert offsets == sorted(offsets)
    spans = []
    for low, high in ((a.start(),opt_b),(opt_b,end)):
        mask = [lo < hi and 2*max(0,min(hi,high)-max(lo,low)) >= hi-lo
                for lo, hi in zip(offsets, offsets[1:])]
        spans.append(torch.tensor(mask, device="cuda"))
    assert not (spans[0] & spans[1]).any() and all(s.any() for s in spans)
    source_is_b = (row["order"]+row["mapping"]) % 2
    original, contrary = spans[source_is_b], spans[1-source_is_b]
    return torch.stack((original, contrary, ~(original | contrary)))


class SourceSplit(native.Handoff):
    state = None

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        result, extra = super().attention(module, q, k, v, mask, *args, **kwargs)
        layer = self.index.get(module)
        if self.state is None or layer not in self.window:
            return result, extra
        bank, pick, mode, clamp = self.state
        assert self.groups.shape == (k.shape[0], 3, len(self.text))
        positions = self.groups[:, pick].any(dim=1).unsqueeze(1).unsqueeze(-1)
        base_k = k.index_select(2, self.text)
        base_v = v.index_select(2, self.text)
        new_k = torch.where(positions, bank[layer][1], base_k) if "K" in mode else base_k
        new_v = torch.where(positions, bank[layer][2], base_v) if "V" in mode else base_v
        shifted_k = native.routes.transplant(k, self.text, new_k)
        shifted_v = native.routes.transplant(v, self.text, new_v)
        edited_q = q
        if clamp:
            edited_q = q.clone()
            edited_q[:, :, -1:] = self.clean[layer][0]
        changed, _ = self.sdpa(module, edited_q, shifted_k, shifted_v, mask, *args, **kwargs)
        result[:, -1] = changed[:, -1]
        # Diagnostic only: head-averaged mass of each text region.
        k_full = shifted_k.float().repeat_interleave(q.shape[1] // k.shape[1],dim=1)
        logits = torch.matmul(edited_q[:, :, -1:].float(), k_full.transpose(-1,-2))
        logits *= kwargs.get("scaling") or q.shape[-1] ** -0.5
        if mask is not None:
            final_mask = mask[:, :, -1:, :k.shape[2]]
            logits = logits.masked_fill(~final_mask, -torch.inf) if final_mask.dtype == torch.bool else logits+final_mask
        avg = logits.softmax(-1).mean(1).squeeze(1).index_select(1, self.text)
        self.attention_mass[layer] = torch.einsum("bn,bgn->bg", avg, self.groups.float()).cpu().tolist()
        return result, extra


def trial(model, study, net, proc, batch, meta, window):
    route = SourceSplit(study)
    route.window = set(window)
    values, audits, checks = [], [], []
    for x, y, subset, _ in lexical.prepare(model, study, net, proc, batch, meta):
        route.text = native.routes.query_indices(x[0]["mask"])["after_audio"]
        route.groups = torch.stack([regions(proc.tokenizer, item, row) for item, row in zip(x,subset,strict=True)])
        assert route.groups.shape[-1] == len(route.text)

        def record(arm, cases=x, mode="route"):
            route.attention_mass = {}
            z = route.run(cases, mode)
            values.extend(dict(r, arm=arm) for r in lexical.shared.v226.row_output(z, subset, proc.tokenizer))
            for layer, items in route.attention_mass.items():
                audits.extend(dict(m, layer=layer, arm=arm, mass=value)
                              for m, value in zip(subset, items, strict=True))
            return z

        with route.installed():
            route.state = None
            start = record("X", mode="capture")
            end = record("Y", y, "capture")
            route.clean = start[2]
            route.state = (start[2], [0,1,2], "KV", True)
            checks.append(native.base.compare(start, record("sham"), 0.))
            for (name, pick), mode, clamp in itertools.product(
                    (("original", [0]), ("contrary",[1]), ("both",[0,1]), ("rest",[2]), ("all",[0,1,2])),
                    ("K","V","KV"), (False,True)):
                route.state = (end[2], pick, mode, clamp)
                record(f"{name}_{mode}_{int(clamp)}")
    return dict(rows=values, attention_mass=audits, checks=checks)


@torch.inference_mode()
def main(model):
    gpu, weights, study, net, proc, revision = lexical.init_model(model)
    window = json.loads((lexical.ROOT/model/"selection.json").read_text())["window"]
    folder = ROOT / model
    folder.mkdir(exist_ok=True)
    runtime = folder / "runtime.json"
    info = dict(host=platform.node(), gpu=gpu, model=model, revision=revision, weights=weights,
                seed=2321214 if model == "omni" else 2331214, torch=torch.__version__,
                transformers=lexical.p.transformers.__version__, window=window,
                code=lexical.p.sha(Path(__file__)), plan=lexical.p.sha(ROOT/"PLAN.md"),
                manifest=lexical.p.sha(MATERIAL/"manifest.json"))
    if not runtime.exists():
        lexical.support.write(runtime, info)
    else:
        saved = json.loads(runtime.read_text())
        assert {k:v for k,v in info.items() if k != "gpu"} == {k:v for k,v in saved.items() if k != "gpu"}
    for i, (batch, meta) in enumerate(lexical.shared.task_pairs(MATERIAL, "single")):
        out = folder/f"{i:02}.json"
        if out.exists():
            continue
        start = time.monotonic()
        tmp = out.with_suffix(".tmp")
        lexical.support.write(tmp, trial(model, study, net, proc, batch, meta, window))
        os.replace(tmp, out)
        print(model,i,round(time.monotonic()-start,2),flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
