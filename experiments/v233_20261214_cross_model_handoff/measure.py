"""Remove and restore text-to-answer attention after the audio intervention."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
def load(ver,name):
    f=next(ROOT.parent.glob(f"{ver}_*"))/"measure.py"
    spec=importlib.util.spec_from_file_location(name,f)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

omni=load("v232","matched_omni")
text=load("v212","handoff_reference")
shared=omni.shared
p,support,base=shared.p,text.support,text.base


def phase_one(model):
    by_model={"omni":"v232","qwen2_audio":"v228","voxtral":"v228","audio_flamingo3":"v230"}
    artifact=next(ROOT.parent.glob(f"{by_model[model]}_*"))/model/"selection.json"
    return json.loads(artifact.read_text())["window"],artifact


def init_model(model):
    if model=="omni":
        gpu,weights,study=omni.init_omni()
        return gpu,weights,study,study.net,study.runner.proc,support.REVISION
    gpu=p.gpu_preflight()
    if model=="audio_flamingo3":
        from transformers import AudioFlamingo3ForConditionalGeneration
        folder,rev,cls=shared.AF3,shared.words.REV,AudioFlamingo3ForConditionalGeneration
    else:
        folder,rev,cls=p.MODELS[model]
    weights={f.name:p.sha(f) for f in sorted(folder.glob("model-*.safetensors"))}
    assert weights==json.loads((shared.words.ROOT/model/"runtime.json").read_text())["weights"]
    p.gpu_preflight()
    torch.manual_seed(2331214)
    torch.backends.cuda.matmul.allow_tf32=False
    proc=p.AutoProcessor.from_pretrained(folder,local_files_only=True)
    proc.tokenizer.padding_side="left"
    net=cls.from_pretrained(folder,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    labels,_=p.label_ids(proc.tokenizer,model)
    reader=shared.v226.DecoderRunner(net,[labels[k][0] for k in ("A","B")])
    return gpu,weights,reader,net,proc,rev


def prepare(model,study,net,proc,batch,meta):
    if model=="omni":
        yield from omni.partitions_omni(study,batch,meta,False)
        return
    if model=="audio_flamingo3":
        x=[]
        for case in batch:
            native=shared.task_input(proc,model,"single",[case])
            rows,_=shared.convert(net,native,model,"single",False)
            x+=rows
        chunks=[list(range(4))] if all(torch.equal(q["mask"],x[0]["mask"]) for q in x) else [[0,2],[1,3]]
    else:
        raw=shared.task_input(proc,model,"single",batch)
        compatible=bool(raw.get("attention_mask",torch.tensor(True)).all())
        chunks=[list(range(4))] if compatible else [[0,2],[1,3]]
    for ix in chunks:
        if model=="audio_flamingo3":
            items=[x[i] for i in ix]
        else:
            inputs=raw if compatible else shared.task_input(proc,model,"single",[batch[i] for i in ix])
            items,_=shared.convert(net,inputs,model,"single",False)
        donors=[items[ix.index(i^2)] for i in ix]
        assert all(torch.equal(a[k],b[k]) for a,b in zip(items,donors,strict=True) for k in ("ids","mask","active","pos"))
        assert all(torch.equal(a["emb"][~a["mask"]],b["emb"][~b["mask"]]) for a,b in zip(items,donors,strict=True))
        yield items,donors,[meta[i] for i in ix],None


@torch.inference_mode()
def main(model):
    phase,source=phase_one(model)
    gpu,weights,study,net,proc,rev=init_model(model)
    route=text.TextHandoff(study)
    depth=len(route.index)
    grid={start:set(range(start,start+4)) for start in range(phase[0]+1,depth-3,2)}
    downstream=set(range(phase[0],depth))
    text.routes.MID=set(phase)
    folder=ROOT/model
    folder.mkdir()
    dev=next(ROOT.parent.glob("v208_*"))
    support.write(folder/"runtime.json",dict(gpu=gpu,weights=weights,revision=rev,host=platform.node(),
        transformer=p.transformers.__version__,code=p.sha(Path(__file__)),plan=p.sha(ROOT/"PLAN.md"),
        selection_sha=p.sha(source),phase=phase,grid={k:sorted(w) for k,w in grid.items()},
        manifests={k:p.sha(v/"manifest.json") for k,v in (("dev",dev),("heldout",p.MATERIAL))}))
    values={k:[] for k in grid}
    for split,material in (("dev",dev),("heldout",p.MATERIAL)):
        if split=="dev":
            variants={f"remove_{k}":w for k,w in grid.items()}
        else:
            dev_scores={k:float(np.mean(v)) for k,v in values.items()}
            start=max(dev_scores,key=dev_scores.get)
            selected=grid[start]
            support.write(folder/"selection.json",dict(window=sorted(selected),scores=dev_scores,selection_time=time.time()))
            variants={"remove":selected,"restore":downstream-selected}
            for offset in (-4,4):
                a=start+offset
                if phase[0]<a and a+4<=depth:
                    variants[f"near_{a}"]=set(range(a,a+4))
            for j in selected:
                variants[f"layer_{j}"]={j}
        dest=folder/split
        dest.mkdir()
        for n,(batch,meta) in enumerate(shared.task_pairs(material,"single")):
            tick=time.monotonic()
            rows,checks=[],[]
            for x,y,subset,_ in prepare(model,study,net,proc,batch,meta):
                with route.installed():
                    route.window=()
                    route.clean_text={}
                    X=route.run(x,"capture")
                    route.text_bank=route.clean_text
                    route.clean_text={}
                    Y=route.run(y,"capture")
                    route.text=text.routes.query_indices(x[0]["mask"])["after_audio"]
                    def forward(window):
                        route.window=window
                        return route.run(x,"route",X[2],Y[2],"after_audio")
                    full=forward(downstream)
                    checks.append(base.compare(X,full,0.))
                    for arm,val in (("X",X),("Y",Y),("relay",forward(())),("full",full)):
                        rows.extend(dict(r,arm=arm) for r in shared.v226.row_output(val,subset,proc.tokenizer))
                    for arm,window in variants.items():
                        scores=forward(window)
                        output=shared.v226.row_output(scores,subset,proc.tokenizer)
                        rows.extend(dict(r,arm=arm) for r in output)
                        if split=="dev":
                            values[int(arm.split("_")[1])].append(shared.v226.score(output))
            support.write(dest/f"{n:02}.json",dict(rows=rows,checks=checks))
            print(model,split,n,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
