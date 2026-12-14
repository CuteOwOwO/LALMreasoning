"""Scan a 7B-specific pitch handoff and test held-out mixed-world prediction."""
import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor

ROOT = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


measure = load(ROOT/"measure.py", "omni7b_native")
world = load(next(ROOT.parent.glob("v208_*/worlds.py")), "pitch_worlds")
project, p = world.PROJECT, measure.p
handoff = measure.base.parent.text
route = handoff.routes
LEVELS = (-500, 0, 500)


def score(values, meta):
    return float(np.mean([(a-b)*(-1)**(row["order"]+row["mapping"])
                         for (a,b),row in zip(values[0].tolist(),meta,strict=True)]))


def setup(model, groups, lights):
    model.clean_text = {}
    X = model.run(groups[500], "capture")
    model.text_bank = model.clean_text
    model.clean_text = {}
    Y = model.run(groups[-500], "capture")
    model.text = route.query_indices(groups[500][0]["mask"])[lights]
    return X,Y


def forward(model, groups, X, Y, removed, arm="after_audio"):
    model.window = removed
    return model.run(groups[500], "route", X[2], Y[2], arm)


@torch.inference_mode()
def main():
    sources = json.loads((p.MATERIAL/"manifest.json").read_text())["items"]
    native = [json.loads(line) for line in (ROOT/"pitch"/"predictions.jsonl").read_text().splitlines()]
    check = world.native_check([dict(r,d=r["logits"][0]-r["logits"][1]) for r in native], LEVELS, len(sources))
    if min(check.values()) < 22:
        print("Clean pitch gate below 22/32 in at least one direction:", check, flush=True)
        return
    gpu = p.gpu_preflight()
    torch.manual_seed(2471214)
    torch.backends.cuda.matmul.allow_tf32 = False
    net, status = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(measure.THINKER,
        dtype=torch.bfloat16,local_files_only=True,attn_implementation="sdpa",output_loading_info=True)
    assert not any(status.values()), status
    net = net.to("cuda").eval()
    proc = Qwen2_5OmniProcessor.from_pretrained(measure.RAW, local_files_only=True)
    study = object.__new__(project.Study)
    study.runner = SimpleNamespace(proc=proc, net=net)
    study.net, study.reader, study.weight = net, net.model, net.lm_head.weight.float()
    study.ids = study.labels()
    model = handoff.TextHandoff(study)
    depth = len(model.index)
    dest = ROOT/"pitch_circuit"
    dest.mkdir()
    dev_root = next(ROOT.parent.glob("v208_*"))
    dev = json.loads((dev_root/"manifest.json").read_text())["items"][:6]
    cached = [world.prepare(study, dev_root, [item], LEVELS) for item in dev]
    audio_windows = {j:set(range(j,min(j+5,depth))) for j in (4,9,14,19,23) if j<depth-2}
    audio_scores = {j:[] for j in audio_windows}
    with model.installed():
        for groups, meta in cached:
            X,Y = setup(model, groups, "after_audio")
            for j, phase in audio_windows.items():
                route.MID = phase
                audio_scores[j].append(score(forward(model, groups, X,Y,()),meta))
    stage1 = min(audio_scores, key=lambda j: np.mean(audio_scores[j]))
    route.MID = audio_windows[stage1]
    text_windows = {j:set(range(j,j+4)) for j in range(stage1+1,depth-3)}
    text_scores = {j:[] for j in text_windows}
    with model.installed():
        for groups, meta in cached:
            X,Y = setup(model, groups, "after_audio")
            for j, span in text_windows.items():
                text_scores[j].append(score(forward(model, groups, X,Y,span),meta))
    stage2 = max(text_scores,key=lambda j:np.mean(text_scores[j]))
    selected = text_windows[stage2]
    downstream = set(range(stage1,depth))
    info = dict(gpu=gpu, seed=2471214, torch=torch.__version__, transformers=p.transformers.__version__,
                stage1=sorted(route.MID), stage2=sorted(selected), audio_scores=audio_scores,
                text_scores=text_scores, code=p.sha(Path(__file__)), design=p.sha(ROOT/"PLAN.md"),
                weight=p.sha(measure.THINKER/"source.json"), native=p.sha(ROOT/"pitch"/"runtime.json"),
                data=p.sha(p.MATERIAL/"manifest.json"), dev=p.sha(dev_root/"manifest.json"))
    (dest/"selection.json").write_text(json.dumps(info,indent=2)+"\n")
    world.r.MID = set(route.MID)
    mixed = world.Mixed(study)
    for index, item in enumerate(sources):
        groups, meta = world.prepare(study, p.MATERIAL, [item], LEVELS)
        with model.installed():
            X,Y = setup(model, groups, "after_audio")
            arms = dict(X=X,Y=Y,relay=forward(model,groups,X,Y,()),
                        remove=forward(model,groups,X,Y,selected),
                        restore=forward(model,groups,X,Y,downstream-selected),
                        off=forward(model,groups,X,Y,downstream),
                        direct=forward(model,groups,X,Y,(),"answer"))
            own = world.p.compare(X, arms["off"], 0.)
            results = {name:world.outputs(out,meta,0,0,proc.tokenizer) for name,out in arms.items()}
        with mixed.installed():
            clean = {level:mixed.run_positions(clip,None,None,[],"capture") for level,clip in groups.items()}
            banks = {level:values[2] for level,values in clean.items()}
            spans = world.prev.positions(groups[0][0],meta[0]["mapping"],proc.tokenizer)
            assert all(world.prev.positions(row,m["mapping"],proc.tokenizer)==spans
                       for row,m in zip(groups[0],meta,strict=True))
            audits = world.validate_native(mixed, groups, banks, clean, spans)
            solo = {(a,b):world.outputs(mixed.mixed(groups[0],banks,spans,a,b),meta,a,b,proc.tokenizer)
                    for a,b in ((0,0),(-500,0),(500,0),(0,-500),(0,500))}
            predictions = world.prediction_rows(solo,meta,LEVELS)
            path = dest/f"{index:02}_seal.json"
            path.write_text(json.dumps(dict(predictions=predictions, own=own,endpoints=audits))+"\n")
            joint = [r for a,b in itertools.product((-500,500),repeat=2)
                     for r in world.outputs(mixed.mixed(groups[0],banks,spans,a,b),meta,a,b,proc.tokenizer)]
        (dest/f"{index:02}_results.json").write_text(json.dumps(dict(handoff=results,
            seal=p.sha(path), joint=joint))+"\n")
        print("pitch circuit",index+1,flush=True)


if __name__ == "__main__":
    main()
