"""Switch the acoustic feature and the question over an identical set of inputs."""
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import time

import torch

ROOT = Path(__file__).resolve().parent
p214 = next(ROOT.parent.glob("v214_*")) / "measure.py"
spec = importlib.util.spec_from_file_location("alternate_sound_tasks", p214)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
base, support, routes = p.base, p.support, p.routes
PAIRS = dict(X=("hh","ll"), P=("lh","hl"), R=("hl","lh"), Y=("ll","hh"))
LATE_OTHER = set(range(19,36)) - {26,27}


def prepare(study, sources):
    processor = study.runner.proc
    cache = base.ExtractorCache(processor.feature_extractor)
    processor.feature_extractor = cache
    study.runner.proc = tap = base.ProcessorTap(processor)
    groups = {task: {k: [] for k in PAIRS} for task in ("pitch","rate")}
    meta = []
    try:
        for row in sources:
            cache.entries.clear()
            wavs = support.load_waves(row)
            for order,mapping in itertools.product(range(2), repeat=2):
                meta.append(dict(source=row["id"],order=order,mapping=mapping))
                for task,dataset in groups.items():
                    for level,names in PAIRS.items():
                        names = names[::-1] if order else names
                        emb,pos = study.cache(*(wavs[k] for k in names), support.TEST[task], mapping)
                        ids = tap.last.input_ids[0].cpu()
                        mask = ids == study.net.config.audio_token_index
                        active = tap.last.attention_mask[0].cpu().bool()
                        assert len(emb)==len(ids)==pos.shape[-1] and active.all()
                        dataset[level].append(dict(emb=emb,pos=pos,ids=ids,mask=mask,active=active))
    finally:
        study.runner.proc = processor
        processor.feature_extractor = cache.extractor
    return groups,meta


@torch.no_grad()
def main():
    gpu = support.ensure_gpu_idle()
    model = json.loads((base.ROOT/"runtime_recover.json").read_text())
    assert model["revision"] == support.REVISION
    assert model["weights"] == {x.name:support.path_sha(x) for x in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    torch.manual_seed(2181214)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = support.Study()
    route = p.parent.TextHandoff(study)
    sources,_ = p.parent.heldout.sources()
    out = ROOT/"results"
    out.mkdir()
    support.write(ROOT/"runtime.json", dict(gpu=gpu,host=platform.node(),seed=2181214, model=model,
        code=support.path_sha(Path(__file__)), plan=support.path_sha(ROOT/"PLAN.md"),
        manifest_sha=support.path_sha(base.PARENT/"manifest.json"), sources=sources))
    for start in range(0,len(sources),2):
        tick=time.monotonic()
        groups,meta=prepare(study,sources[start:start+2])
        rows,checks=[],{}
        decode=study.runner.proc.tokenizer.decode
        with route.installed():
            for task,dataset in groups.items():
                clean={}
                route.window=()
                for world,cases in dataset.items():
                    ix=dataset["X"]
                    for x,y in zip(ix,cases,strict=True):
                        assert all(torch.equal(x[k],y[k]) for k in ("ids","pos","mask","active"))
                        assert torch.equal(x["emb"][~x["mask"]],y["emb"][~y["mask"]])
                    route.clean_text={}
                    clean[world]=route.run(cases,"capture")
                    if world=="X":
                        route.text_bank=route.clean_text
                    rows.extend(dict(r,task=task,arm="clean") for r in
                                base.result_rows(*clean[world][:2],meta,world,-1,decode))
                route.text=routes.query_indices(dataset["X"][0]["mask"])["after_audio"]
                for arm,window in (("relay",()),("restore",LATE_OTHER)):
                    route.window=window
                    for world in ("P","R","Y"):
                        result=route.run(dataset["X"],"route",clean["X"][2],clean[world][2],"after_audio")
                        rows.extend(dict(r,task=task,arm=arm) for r in
                                    base.result_rows(*result[:2],meta,world,-1,decode))
                route.window=set(range(19,36))
                result=route.run(dataset["X"],"route",clean["X"][2],clean["Y"][2],"after_audio")
                checks[task]=base.compare(clean["X"],result,0.)
        support.write(out/f"{start//2:03}.json",dict(rows=rows,checks=checks))
        print(start//2,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    main()
