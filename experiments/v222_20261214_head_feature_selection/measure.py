"""Verify that selected heads preserve task-dependent feature selection."""
import importlib.util
import json
from pathlib import Path
import platform
import random
import time

import torch

ROOT=Path(__file__).resolve().parent


def load(ver,name):
    file=next(ROOT.parent.glob(f"{ver}_*"))/"measure.py"
    spec=importlib.util.spec_from_file_location(name,file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


head=load("v216","feature_head_parent")
feature=load("v218","feature_source_parent")
routes,base,support=head.routes,head.base,head.support


@torch.no_grad()
def main():
    gpu=support.ensure_gpu_idle()
    model=json.loads((base.ROOT/"runtime_recover.json").read_text())
    assert model["revision"]==support.REVISION
    assert model["weights"]=={x.name:support.path_sha(x) for x in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    torch.manual_seed(2221214)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    study=support.Study()
    route=head.HeadRoutes(study)
    chosen=head.ROOT/"summary.json"
    tab=head.arm_table("heldout",json.loads(chosen.read_text()),study.reader.config.num_attention_heads)
    selected=tab["restore_top4"][1]
    rng=random.Random(2221214)
    nh=study.reader.config.num_attention_heads
    for i in range(4):
        group={j:rng.sample([h for h in range(nh) if h not in ids],len(ids))
               for j,ids in sorted(selected.items())}
        tab[f"random{i}"]=("restore",group)
    names=("relay","none","restore_top4","restore_matched4",*(f"random{i}" for i in range(4)))
    sources,_=head.p.heldout.sources()
    feature.PAIRS={k:v for k,v in feature.PAIRS.items() if k in ("X","P","R")}
    dest=ROOT/"results"
    dest.mkdir()
    support.write(ROOT/"runtime.json",dict(gpu=gpu,host=platform.node(),seed=2221214,model=model,
        code=support.path_sha(Path(__file__)),plan=support.path_sha(ROOT/"PLAN.md"),screen_sha=support.path_sha(chosen),
        manifest_sha=support.path_sha(base.PARENT/"manifest.json"),source=sources,arms={k:tab[k] for k in names}))
    for start in range(0,len(sources),2):
        tick=time.monotonic()
        data,meta=feature.prepare(study,sources[start:start+2])
        rows,checks=[],{}
        with route.installed():
            for task,cases in data.items():
                route.window=()
                route.clean_text={}
                x=route.run(cases["X"],"capture")
                route.text_bank=route.clean_text
                banks={"X":x[2]}
                for k in ("P","R"):
                    assert all(torch.equal(a[f],b[f]) for a,b in zip(cases["X"],cases[k],strict=True)
                               for f in ("ids","mask","active","pos"))
                    route.clean_text={}
                    banks[k]=route.run(cases[k],"capture")[2]
                route.text=routes.query_indices(cases["X"][0]["mask"])["after_audio"]
                for name in names:
                    mode,selection=tab[name]
                    assert mode=="restore"
                    route.restore=True
                    route.window=head.ALL
                    route.heads=selection
                    for k in ("P","R"):
                        got=route.run(cases["X"],"route",x[2],banks[k],"after_audio")
                        if name=="none":
                            checks[task+"_"+k]=base.compare(x,got,0.)
                        rows.extend(dict(r,task=task,arm=name) for r in
                                    base.result_rows(*got[:2],meta,k,-1,study.runner.proc.tokenizer.decode))
        support.write(dest/f"{start//2:03}.json",dict(rows=rows,checks=checks))
        print(start//2,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    main()
