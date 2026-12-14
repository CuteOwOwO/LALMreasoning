"""Check the pitch handoff on fixed new acoustic tasks and stimuli."""
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]


def load(version, file, name):
    path = next(EXPERIMENTS.glob(f"{version}_*")) / file
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


parent = load("v212", "measure.py", "text_handoff")
audio = load("v208", "worlds.py", "pitch_worlds")
base, support, routes = parent.base, parent.support, parent.routes
MID = (19, 24)
ALL = set(range(19, 36))
WINDOWS = dict(before={24, 25}, handoff={26, 27}, after={28, 29}, layer27={27})


def rate_batch(study, sources):
    pool = base.ExtractorCache(study.runner.proc.feature_extractor)
    processor = study.runner.proc
    processor.feature_extractor = pool
    study.runner.proc = tap = base.ProcessorTap(processor)
    groups, meta = {"X": [], "Y": []}, []
    try:
        for row in sources:
            pool.entries.clear()
            waves = support.load_waves(row)
            for order, mapping in itertools.product(range(2), repeat=2):
                meta.append(dict(source=row["id"], order=order, mapping=mapping))
                for branch, names in (("X", ("lh", "ll")), ("Y", ("ll", "lh"))):
                    names = names[::-1] if order else names
                    emb, pos = study.cache(*(waves[k] for k in names), support.TEST["rate"], mapping)
                    ids = tap.last.input_ids[0].cpu()
                    mask = ids == study.net.config.audio_token_index
                    active = tap.last.attention_mask[0].cpu().bool()
                    assert len(emb) == len(ids) == pos.shape[-1] and active.all()
                    groups[branch].append(dict(emb=emb, pos=pos, ids=ids, mask=mask, active=active))
    finally:
        processor.feature_extractor = pool.extractor
        study.runner.proc = processor
    return groups, meta


def question_mapping(study, case, mapping, task):
    tokenizer = study.runner.proc.tokenizer
    question = support.TEST[task]
    prompt = support.prompt(question, mapping)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    boundaries = (prompt.index(question), prompt.index("A: ", prompt.index(question)), prompt.index("Answer with"))
    cursor, selected = 0, []
    for i, (token, is_audio) in enumerate(zip(case["ids"].tolist(), case["mask"].tolist())):
        if i and is_audio and bool(case["mask"][i-1]):
            continue
        assert encoded.input_ids[cursor] == token
        start, end = encoded.offset_mapping[cursor]
        cursor += 1
        left, _, right = boundaries
        if max(start, left) < min(end, right):
            selected.append(i)
    assert cursor == len(encoded.input_ids)
    return torch.tensor(selected, dtype=torch.long, device="cuda")


def forward(study, route, groups, meta, dataset):
    task = "rate" if dataset == "rate" else "pitch"
    for x, y in zip(groups["X"], groups["Y"], strict=True):
        assert all(torch.equal(x[key], y[key]) for key in ("ids", "pos", "mask", "active"))
        assert torch.equal(x["emb"][~x["mask"]], y["emb"][~y["mask"]])
    with route.installed():
        route.window = ()
        route.clean_text = {}
        x = route.run(groups["X"], "capture")
        route.text_bank = route.clean_text
        route.clean_text = {}
        y = route.run(groups["Y"], "capture")
        route.text = routes.query_indices(groups["X"][0]["mask"])["after_audio"]
        rows, checks = [], {}
        def record(label, result):
            rows.extend(base.result_rows(*result[:2], meta, label, -1, study.runner.proc.tokenizer.decode))
        for branch, result in (("X", x), ("Y", y)):
            record(branch, result)
        record("direct", route.run(groups["X"], "route", x[2], y[2], "answer"))
        record("relay", route.run(groups["X"], "route", x[2], y[2], "after_audio"))
        windows = {"full": ALL}
        for label, win in WINDOWS.items():
            windows["remove_" + label] = win
            windows["restore_" + label] = ALL - win
        for label, win in windows.items():
            route.window = win
            result = route.run(groups["X"], "route", x[2], y[2], "after_audio")
            if label == "full":
                checks[label] = base.compare(x, result, 0.)
            record(label, result)
        route.window = ()
        qm = [question_mapping(study, case, m["mapping"], task) for case, m in zip(groups["X"], meta)]
        assert all(torch.equal(qm[0], entry) for entry in qm)
        original = routes.query_indices
        def with_qm(mask):
            return dict(original(mask), qm=qm[0])
        routes.query_indices = with_qm
        try:
            record("qm", route.run(groups["X"], "route", x[2], y[2], "qm"))
        finally:
            routes.query_indices = original
        if dataset == "rate":
            old = routes.MID
            try:
                for start in (10, 28):
                    routes.MID = set(range(start, start + 5))
                    record(f"route_{start}", route.run(groups["X"], "route", x[2], y[2], "after_audio"))
            finally:
                routes.MID = old
    return dict(rows=rows, checks=checks)


@torch.no_grad()
def main(root, dataset):
    gpu = support.ensure_gpu_idle()
    model = json.loads((base.ROOT / "runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {p.name: support.path_sha(p) for p in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    seed = 2151214 if dataset == "rate" else 2141214
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    route = parent.TextHandoff(study)
    material = next(EXPERIMENTS.glob("v209_*")) if dataset == "sentence" else base.PARENT
    source_file = material / "manifest.json"
    if dataset == "sentence":
        sources = json.loads(source_file.read_text())["items"]
    else:
        sources, _ = parent.heldout.sources()
    assert len(sources) == 32
    support.write(root / "runtime.json", dict(model=model, host=platform.node(), gpu=gpu, seed=seed,
        input_manifest_sha=support.path_sha(source_file), plan=support.path_sha(root/"PLAN.md"),
        code=support.path_sha(Path(__file__)), source_ids=[s.get("source",s.get("id")) for s in sources]))
    out = root / "results"
    out.mkdir()
    for i in range(0, len(sources), 2):
        tick = time.monotonic()
        if dataset == "sentence":
            data, meta = audio.prepare(study, material, sources[i:i+2], [500,-500])
            groups = {"X": data[500], "Y": data[-500]}
        else:
            groups, meta = rate_batch(study, sources[i:i+2])
        support.write(out / f"{i//2:03}.json", forward(study, route, groups, meta, dataset))
        print(i//2, round(time.monotonic()-tick,2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
