"""Frozen native pitch forwards with suffix replacement of audio-only K/V."""
from contextlib import contextmanager
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v182_*"))
# Load the v182 study by filename. Its internal "from run" must still resolve to v084.
sys.path.insert(0, str(PARENT))
spec = importlib.util.spec_from_file_location("v182_identical_speech_runner", PARENT/"run.py")
v182 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v182)
from cached_worker import ExtractorCache

CONDITIONS = dict(X=("hl", "ll"), Y=("ll", "hl"), C=("hh", "lh"))
BATCH = 8
PROJECTIONS = ("k_proj", "v_proj")
SEED = 1881214
LABELS = ("A", "B")


def jsonl(path, rows):
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False)+"\n")


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class ProcessorTap:
    def __init__(self, processor):
        self.processor = processor
        self.last = None

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def __call__(self, *args, **kwargs):
        self.last = self.processor(*args, **kwargs)
        return self.last


def prepare(study, sources):
    proc = study.runner.proc
    cache = ExtractorCache(proc.feature_extractor)
    proc.feature_extractor = cache
    study.runner.proc = tap = ProcessorTap(proc)
    groups = {cond: [] for cond in CONDITIONS}
    metadata = []
    try:
        for s in sources:
            cache.entries.clear()
            waves = v182.load_waves(s)
            for order, mapping in itertools.product(range(2), repeat=2):
                metadata.append(dict(source=s["id"], order=order, mapping=mapping))
                for cond, clip_names in CONDITIONS.items():
                    names = clip_names[::(-1 if order else 1)]
                    emb, pos = study.cache(*(waves[name] for name in names), v182.TEST["pitch"], mapping)
                    inp = tap.last
                    ids = inp.input_ids[0].cpu()
                    mask = ids == study.net.config.audio_token_index
                    active = inp.attention_mask[0].cpu().bool()
                    assert active.all() and len(emb) == pos.shape[-1] == len(ids)
                    assert int((mask & ~mask.roll(1)).sum()) == 2
                    assert int(mask.sum()) > 0 and int(mask.sum()) % 2 == 0
                    groups[cond].append(dict(emb=emb, pos=pos, ids=ids, mask=mask, active=active))
    finally:
        study.runner.proc = proc
        proc.feature_extractor = cache.extractor
    for x,y,c in zip(*groups.values(), strict=True):
        for pair in (y,c):
            for key in ("ids", "mask", "pos", "active"):
                assert torch.equal(x[key], pair[key]), key
            assert torch.equal(x["emb"][~x["mask"]], pair["emb"][~pair["mask"]])
    return dict(metadata=metadata, groups=groups)


class Replay:
    def __init__(self, study):
        self.study = study
        self.layers = study.reader.layers
        self.size = 2*len(self.layers)
        self.mode = None

    def hook(self, i):
        def transform(module, args, output):
            assert i not in self.seen
            self.seen.add(i)
            assert output.ndim == 3 and output.shape[0] == self.batch
            if self.mode == "capture":
                self.saved[i] = output.index_select(1, self.indices)
            elif self.mode == "patch" and i//2 >= self.k:
                replacement = self.donor[i]
                assert tuple(replacement.shape) == (self.batch, len(self.indices), output.shape[-1])
                new = output.clone()
                new.index_copy_(1, self.indices, replacement)
                return new
        return transform

    @contextmanager
    def armed(self):
        handles = []
        for j, layer in enumerate(self.layers):
            for p, name in enumerate(PROJECTIONS):
                handle = getattr(layer.self_attn, name).register_forward_hook(self.hook(2*j+p))
                handles.append(handle)
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            self.mode = None

    def forward(self, items, mode="clean", donor=None, k=None):
        self.mode, self.donor, self.k = mode, donor, k
        self.seen, self.saved = set(), {}
        self.batch = len(items)
        mask = items[0]["mask"]
        assert all(torch.equal(mask, case["mask"]) for case in items)
        self.indices = mask.nonzero().flatten().to("cuda")
        logits = self.study.logits([(case["emb"], case["pos"]) for case in items], full=True)
        assert len(self.seen) == self.size
        return logits[:, self.study.ids].cpu(), logits.argmax(dim=1).cpu(), self.saved


def compare(reference, actual, tol):
    error = float((reference[0]-actual[0]).abs().max())
    assert error <= tol, (error, tol, reference[0].tolist(), actual[0].tolist())
    assert torch.equal(reference[1], actual[1])
    return error


def base_batch(replay, groups, dense_check):
    # Repeated clean X/Y/C define the numerical noise floor for this fixed batch.
    clean = {}
    donors = {}
    repeat_error = 0.
    for cond, items in groups.items():
        reference = replay.forward(items)
        captured = replay.forward(items, "capture")
        repeat_error = max(repeat_error, float((reference[0] - captured[0]).abs().max()))
        assert torch.equal(reference[1], captured[1])
        for z in captured[2].values():
            assert z.ndim == 3 and z.shape[:2] == (len(items), int(items[0]["mask"].sum()))
        clean[cond] = reference
        donors[cond] = captured[2]
    L = len(replay.layers)
    errors = dict(repeat=repeat_error, donor_zero={}, original_last={}, identity={})
    for cond in ("Y", "C"):
        zero = replay.forward(groups["X"], "patch", donors[cond], 0)
        last = replay.forward(groups["X"], "patch", donors[cond], L)
        errors["donor_zero"][cond] = compare(clean[cond], zero, repeat_error)
        errors["original_last"][cond] = compare(clean["X"], last, repeat_error)
    self_ks = range(L+1) if dense_check else (0, L//2, L)
    for k in self_ks:
        out = replay.forward(groups["X"], "patch", donors["X"], k)
        errors["identity"][k] = compare(clean["X"], out, repeat_error)
    return clean, donors, errors


def result_rows(logits, tops, metadata, donor, k, decoder):
    return [dict(meta, donor=donor, k=k, logits=values, top=top, decoded=decoder([top]))
            for meta, values, top in zip(metadata, logits.tolist(), tops.tolist(), strict=True)]


def get_study(mode):
    idle = v182.ensure_gpu_idle()
    weights = {p.name: v182.path_sha(p) for p in v182.MODEL.glob("*.safetensors")}
    earlier = json.loads((PARENT/"results"/"runtime_a.json").read_text())
    assert weights == earlier["weights"] and v182.REVISION == earlier["revision"]
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = v182.Study()
    assert not study.net.training and not study.reader.training and study.ids == [32, 33]
    frozen = [p for p in study.net.parameters() if p.requires_grad]
    assert not frozen
    paths = (ROOT/"measure.py", ROOT/"PLAN.md", PARENT/"run.py", PARENT/"stimuli.py",
             next(ROOT.parent.glob("v084_*/run.py")), next(ROOT.parent.glob("v064_*/engine.py")))
    v182.write(ROOT/f"runtime_{mode}.json", dict(
        host=platform.node(), resource=idle, revision=v182.REVISION, weights=weights,
        manifest=v182.path_sha(PARENT/"manifest.json"), seed=SEED, batch=BATCH, answer_ids=study.ids,
        layers=len(study.reader.layers), python=platform.python_version(), torch=torch.__version__,
        transformers=transformers.__version__, numpy=np.__version__, dtype="bfloat16+fp32_head",
        scripts={str(p.relative_to(ROOT.parent)):v182.path_sha(p) for p in paths}))
    return study


def batches(bundle):
    metadata, groups = bundle["metadata"], bundle["groups"]
    for i in range(0, len(metadata), BATCH):
        yield i//BATCH, metadata[i:i+BATCH], {name: items[i:i+BATCH] for name, items in groups.items()}


def parity_rows(rows, reports, L):
    by_key = {(x["id"], x["order"], x["mapping"]):x
              for x in reports if x.get("task") == "pitch" and x.get("kind") == "single"}
    saved = {}
    max_logit_delta = 0.
    top_diffs = 0
    for x in rows:
        key = x["source"], x["order"], x["mapping"]
        v = by_key[key]
        assert x["donor"] == "X" and x["k"] == L
        max_logit_delta = max(max_logit_delta, *(abs(a-b) for a,b in zip(x["logits"], v["cand"])))
        top_diffs += int(x["top"] != v["top"])
        a,b = x["logits"]
        saved[key] = a-b
    def rank(src):
        vals = [saved[src,o,m] * (-1)**(o+m) for o,m in itertools.product(range(2), repeat=2)]
        return float(np.mean(vals))
    scores = [rank(src) for src in sorted({x[0] for x in saved})]
    return dict(strict_higher=int(sum(s > 0 for s in scores)), ties=int(sum(s == 0 for s in scores)),
                source_count=len(scores), max_v182_logit_error=max_logit_delta, v182_top_changes=top_diffs)


def preflight(study, replay, recover=False):
    manifest = json.loads((PARENT/"manifest.json").read_text())
    train = [r for r in manifest["data"] if r["split"] == "train"][:4]
    test = [r for r in manifest["data"] if r["split"] == "test"]
    assert len(test) == 64 and all(r["word"] in ("left", "right") for r in test)
    L = len(replay.layers)
    debug = prepare(study, train)
    one = {c: items[:1] for c,items in debug["groups"].items()}
    all_checks = []
    with replay.armed():
        _, donor, checks = base_batch(replay, one, False)
        all_checks.append(dict(mode="single", errors=checks, example_kv_shapes=[list(donor["Y"][i].shape)
                                                                              for i in (0,1)]))
        for b, _, cases in batches(debug):
            _, _, checks = base_batch(replay, cases, dense_check=(b == 0))
            all_checks.append(dict(mode="debug_batch", batch=b, errors=checks))
    print("TRAIN ENDPOINTS PASSED", flush=True)
    out = ROOT/"inputs"
    if recover:
        assert len(list(out.glob("*.pt"))) == 32
        assert not (ROOT/"clean.jsonl").exists() and not (ROOT/"audit.json").exists()
    else:
        out.mkdir()
    clean = []
    checks_test = []
    for i in range(0, len(test), BATCH//4):
        block = i//(BATCH//4)
        path = out/f"{block:03}.pt"
        if recover:
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            assert bundle["metadata"] == [
                dict(source=source["id"], order=order, mapping=mapping)
                for source in test[i:i+BATCH//4]
                for order, mapping in itertools.product(range(2), repeat=2)
            ]
        else:
            bundle = prepare(study, test[i:i+BATCH//4])
            torch.save(bundle, path)
        with replay.armed():
            refs, _, checks = base_batch(replay, bundle["groups"], dense_check=False)
        check_entry = dict(block=block, input_sha=v182.path_sha(out/f"{block:03}.pt"), **checks)
        checks_test.append(check_entry)
        for cond, value in refs.items():
            clean.extend(result_rows(*value[:2], bundle["metadata"], cond, L, study.runner.proc.tokenizer.decode))
        print("clean block", block, flush=True)
    old = json.loads((PARENT/"results"/"base.json").read_text())["rows"]
    parity = parity_rows([x for x in clean if x["donor"] == "X"], old, L)
    print("PARITY", parity, flush=True)
    jsonl(ROOT/"clean.jsonl", clean)
    audit = dict(train=all_checks, test=checks_test, parity=parity)
    v182.write(ROOT/"audit.json", audit)
    assert (parity["strict_higher"],parity["source_count"],parity["ties"]) == (51,64,0), parity


def sweep(study, replay, shard):
    assert shard in (0, 1)
    audit = json.loads((ROOT/"audit.json").read_text())
    parity = audit["parity"]
    assert parity["strict_higher"] == 51 and parity["source_count"] == 64 and parity["ties"] == 0
    directory = ROOT/f"sweep_{shard}"
    directory.mkdir()
    refs = load_jsonl(ROOT/"clean.jsonl")
    keyed = {(r["source"],r["order"],r["mapping"],r["donor"]):r for r in refs}
    L = len(replay.layers)
    decoder = study.runner.proc.tokenizer.decode
    for block in range(shard, 32, 2):
        start = time.monotonic()
        path = ROOT/"inputs"/f"{block:03}.pt"
        assert audit["test"][block]["input_sha"] == v182.path_sha(path)
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        meta, groups = bundle["metadata"], bundle["groups"]
        rows = []
        with replay.armed():
            clean, donors, local = base_batch(replay, groups, dense_check=False)
            for c, (cand,tops,_) in clean.items():
                stored = [keyed[m["source"],m["order"],m["mapping"],c] for m in meta]
                ref = torch.tensor([s["logits"] for s in stored])
                ref_top = torch.tensor([s["top"] for s in stored])
                tolerance = max(local["repeat"], audit["test"][block]["repeat"])
                compare((ref, ref_top), (cand, tops), tolerance)
            for donor in ("Y", "C"):
                for k in range(L+1):
                    cand, tops, _ = replay.forward(groups["X"], "patch", donors[donor], k)
                    rows.extend(result_rows(cand, tops, meta, donor, k, decoder))
        jsonl(directory/f"{block:03}.jsonl", rows)
        v182.write(directory/f"{block:03}_endpoints.json", local)
        print("swept block", block, round(time.monotonic()-start, 1), flush=True)


@torch.no_grad()
def main():
    mode = sys.argv[1]
    assert mode in ("preflight", "recover", "sweep0", "sweep1")
    study = get_study(mode)
    replay = Replay(study)
    if mode in ("preflight", "recover"):
        preflight(study, replay, recover=(mode == "recover"))
    else:
        sweep(study, replay, int(mode[-1]))


if __name__ == "__main__":
    main()
