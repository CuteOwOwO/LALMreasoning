"""Hold head selection fixed across acoustic attributes and sentence lengths."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import torch

ROOT=Path(__file__).resolve().parent


def load(version,name):
    path=next(ROOT.parent.glob(f"{version}_*"))/"measure.py"
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


head=load("v216","selected_head_runner")
materials=load("v214","pitch_and_rate_materials")
base,support,routes=head.base,head.support,head.routes


@torch.no_grad()
def main(mode):
    gpu=support.ensure_gpu_idle()
    model=json.loads((base.ROOT/"runtime_recover.json").read_text())
    assert model["revision"]==support.REVISION
    assert model["weights"]=={p.name:support.path_sha(p) for p in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    seed=2201214
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    study=support.Study()
    route=head.HeadRoutes(study)
    dest=ROOT/mode
    dest.mkdir()
    out=dest/"results"
    out.mkdir()
    ht=head.ROOT/"summary.json"
    sel=json.loads(ht.read_text())
    arms={k:v for k,v in head.arm_table("heldout",sel,study.reader.config.num_attention_heads).items() if "2" not in k}
    material=next(ROOT.parent.glob("v209_*")) if mode=="sentence" else base.PARENT
    source_file=material/"manifest.json"
    sources=(json.loads(source_file.read_text())["items"] if mode=="sentence" else head.p.heldout.sources()[0])
    support.write(dest/"runtime.json",dict(model=model,gpu=gpu,host=platform.node(),seed=seed,
        code=support.path_sha(Path(__file__)),plan=support.path_sha(ROOT/"PLAN.md"),head_sha=support.path_sha(ht),
        arms=arms,answer_ids=study.ids,input_manifest_sha=support.path_sha(source_file),source_ids=[x.get("source",x.get("id")) for x in sources]))
    for start in range(0,len(sources),2):
        now=time.monotonic()
        if mode=="sentence":
            data,meta=materials.audio.prepare(study,material,sources[start:start+2],[0,500,-500])
            groups={"X":data[500],"Y":data[-500]}
        else:
            groups,meta=materials.rate_batch(study,sources[start:start+2])
        assert all(torch.equal(a[k],b[k]) for a,b in zip(groups["X"],groups["Y"],strict=True) for k in ("ids","mask","pos","active"))
        decode=study.runner.proc.tokenizer.decode
        rows,checks=[],{}
        with route.installed():
            route.window=()
            route.clean_text={}
            x=route.run(groups["X"],"capture")
            route.text_bank=route.clean_text
            route.clean_text={}
            y=route.run(groups["Y"],"capture")
            for name,z in (("X",x),("Y",y)):
                rows+=base.result_rows(*z[:2],meta,name,-1,decode)
            route.text=routes.query_indices(groups["X"][0]["mask"])["after_audio"]
            for name,(operation,selection) in arms.items():
                route.restore=operation=="restore"
                route.heads=selection
                route.window=head.ALL if route.restore else set(selection)
                z=route.run(groups["X"],"route",x[2],y[2],"after_audio")
                if name=="none":
                    checks[name]=base.compare(x,z,0.)
                rows+=base.result_rows(*z[:2],meta,name,-1,decode)
        support.write(out/f"{start//2:03}.json",dict(rows=rows,checks=checks))
        print(mode,start//2,round(time.monotonic()-now,2),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
