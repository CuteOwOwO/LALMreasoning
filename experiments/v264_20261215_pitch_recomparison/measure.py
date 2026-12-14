"""Use the same text KV across multiple new acoustic comparators."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
parent_path = next(ROOT.parent.glob("v261_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("native_handoff", parent_path)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
exp, base, support, routes = native.exp, native.base, native.support, native.routes

ORIGINAL_FIRST = -500
DONORS = (0, 500)
COMPARATORS = (250, 0, -250, -500)
OLD_SECOND = 500


class Recomparison(routes.Routes):
    sources = None
    window = ()
    destination = None

    def attention(self, module, q, k, v, mask, *args, **kwargs):
        if module not in self.index:
            return self.sdpa(module, q, k, v, mask, *args, **kwargs)
        layer = self.index[module]
        assert layer not in self.seen
        self.seen.add(layer)
        if self.mode == "capture":
            self.saved[layer] = {
                span: (k.index_select(2, indices), v.index_select(2, indices))
                for span, indices in self.spans.items()
            }
        result, extra = self.sdpa(module, q, k, v, mask, *args, **kwargs)
        if self.sources is not None and layer in self.window:
            span, bank = self.sources
            kd, vd = bank[layer][span]
            altered, _ = self.sdpa(module, q, routes.transplant(k, self.spans[span], kd),
                                   routes.transplant(v, self.spans[span], vd), mask, *args, **kwargs)
            result.index_copy_(1, self.destination, altered.index_select(1, self.destination))
        return result, extra


def prepare(study, material, sources):
    processor = study.runner.proc
    previous = processor.feature_extractor
    pool = base.ExtractorCache(previous)
    processor.feature_extractor = pool
    study.runner.proc = tap = base.ProcessorTap(processor)
    pairs = {(first, second) for first in (ORIGINAL_FIRST, *DONORS) for second in (*COMPARATORS, OLD_SECOND)}
    groups = {pair: [] for pair in sorted(pairs)}
    metadata = []
    try:
        for source in sources:
            pool.entries.clear()
            left = {i: exp.audio.read_audio(material, source["bank"][str(i)]["wav"][0])
                    for i in (ORIGINAL_FIRST, *DONORS)}
            right = {i: exp.audio.read_audio(material, source["bank"][str(i)]["wav"][1])
                     for i in (*COMPARATORS, OLD_SECOND)}
            for mapping in (0, 1):
                metadata.append(dict(source=source["source"], order=0, mapping=mapping))
                for pair in groups:
                    first, second = pair
                    emb, pos = study.cache(left[first], right[second], support.TEST["pitch"], mapping)
                    ids = tap.last.input_ids[0].cpu()
                    mask = ids == study.net.config.audio_token_index
                    active = tap.last.attention_mask[0].cpu().bool()
                    assert active.all()
                    groups[pair].append(dict(emb=emb, pos=pos, ids=ids, mask=mask, active=active))
    finally:
        processor.feature_extractor = previous
        study.runner.proc = processor
    for aligned in zip(*groups.values(), strict=True):
        x = aligned[0]
        for y in aligned[1:]:
            assert all(torch.equal(x[key], y[key]) for key in ("ids", "pos", "mask", "active"))
            assert torch.equal(x["emb"][~x["mask"]], y["emb"][~y["mask"]])
    return groups, metadata


def evaluate(study, groups, meta):
    model = Recomparison(study)
    rows = []
    token = study.runner.proc.tokenizer
    case = next(iter(groups.values()))[0]
    mask = case["mask"]
    positions = torch.arange(len(mask), device="cuda")
    audio_positions = positions[mask.cuda()]
    split = (audio_positions[1:] - audio_positions[:-1] > 1).nonzero().flatten()
    assert len(split) == 1
    first_end, second_start = audio_positions[split.item():split.item()+2].tolist()
    second_end = audio_positions[-1].item()
    stem = exp.question_mapping(study, case, 0, "pitch")[0].item()
    model.spans = {"between": positions[(positions > first_end) & (positions < second_start)],
                   "after_audio": positions[(positions > second_end) & (positions < stem)]}
    assert all(len(selected) for selected in model.spans.values())
    native_runs = {}

    def record(label, pair, mode="read"):
        result = model.run(groups[pair], mode)
        rows.extend(base.result_rows(*result[:2], meta, label, -1, token.decode))
        return result

    with model.installed():
        for pair in groups:
            native_runs[pair] = record(f"clean_{pair[0]}_{pair[1]}", pair, "capture")
        # Changing the second waveform cannot change the between-audio states.
        for donor in DONORS:
            x, y = (native_runs[donor, ref][2] for ref in (OLD_SECOND, -500))
            for layer in model.index.values():
                for a, b in zip(x[layer]["between"], y[layer]["between"], strict=True):
                    assert torch.equal(a, b)
        for comparator in COMPARATORS:
            pair = (ORIGINAL_FIRST, comparator)
            model.window = set(range(36))
            model.destination = positions[-1:]
            model.sources = ("between", native_runs[pair][2])
            base.compare(native_runs[pair], record(f"sham_{comparator}", pair), 0.)
            for donor in DONORS:
                bank = native_runs[donor, OLD_SECOND][2]
                for span in model.spans:
                    model.sources = (span, bank)
                    for dest_label, destination, window in (
                        ("final", positions[-1:], {26, 27}),
                        ("later_text", positions[positions >= stem], set(range(36))),
                    ):
                        model.destination, model.window = destination, window
                        record(f"{span}_{dest_label}_{donor}_{comparator}", pair)
    return rows


@torch.no_grad()
def main():
    gpu = support.ensure_gpu_idle()
    model = json.loads((base.ROOT / "runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {p.name: support.path_sha(p) for p in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    seed = 2641215
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    material = next(ROOT.parent.glob("v209_*"))
    manifest = material / "manifest.json"
    sources = json.loads(manifest.read_text())["items"]
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    runtime = ROOT / "runtime.json"
    if not runtime.exists():
        support.write(runtime, dict(model=model, host=platform.node(), gpu=gpu, seed=seed,
            torch=torch.__version__, python=platform.python_version(),
            input_manifest_sha=support.path_sha(manifest), design_sha=support.path_sha(ROOT / "README.md"),
            code_sha=support.path_sha(Path(__file__))))
    for i in range(0, len(sources), 2):
        file = dest / f"{i//2:03}.json"
        if file.exists():
            continue
        start = time.monotonic()
        groups, meta = prepare(study, material, sources[i:i+2])
        support.write(file, dict(rows=evaluate(study, groups, meta)))
        print(i//2, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    main()
