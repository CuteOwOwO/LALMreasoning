"""Run Omni on the exact native single-audio lexical task."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
source=next(ROOT.parent.glob("v227_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("matched_lexical_route",source)
shared=importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
routing,p,support=shared.routing,shared.p,shared.support


def omni_inputs(study,batch):
    text,waves=[],[]
    for row,paths in batch:
        a,b=row["options"][::(-1 if row["mapping"] else 1)]
        text.append(f"{support.START}Recording: {support.AUDIO}\nWhich phrase is spoken in the recording?\n"
                    f"A: {a}\nB: {b}\nAnswer with A or B.\n{support.SUFFIX}")
        waves.append(p.qwen_wave(paths[0]))
    return study.runner.proc(text=text,audio=waves,sampling_rate=16000,return_tensors="pt",padding=True)


def omni_convert(study,batch,native=False):
    bundle=omni_inputs(study,batch).to("cuda")
    assert bundle.attention_mask.all()
    mask=bundle.input_ids.eq(study.net.config.audio_token_index)
    assert ((mask&~mask.roll(1,1)).sum(1)==1).all()
    result={}
    def read(_,args,kwargs):
        result["emb"]=kwargs["inputs_embeds"].detach().cpu()
        result["pos"]=kwargs["position_ids"].detach().cpu()
        if not native:
            raise shared.v226.Captured
    hook=study.reader.register_forward_pre_hook(read,with_kwargs=True)
    output=None
    try:
        output=study.net(**bundle,use_cache=False).logits[:,-1].float().cpu()
    except shared.v226.Captured:
        pass
    finally:
        hook.remove()
    inputs=[dict(emb=emb,pos=pos,ids=ids,mask=m,active=torch.ones_like(m))
            for emb,pos,ids,m in zip(result["emb"],result["pos"].transpose(0,1),bundle.input_ids.cpu(),mask.cpu(),strict=True)]
    return inputs,output


def partitions_omni(study,batch,meta,native):
    trial=omni_inputs(study,batch)
    same=bool(trial.attention_mask.all())
    parts=[list(range(4))] if same else [[0,2],[1,3]]
    for ids in parts:
        x,base=omni_convert(study,[batch[i] for i in ids],native)
        y=[x[ids.index(i^2)] for i in ids]
        assert all(torch.equal(a[k],b[k]) for a,b in zip(x,y,strict=True) for k in ("ids","mask","active","pos"))
        assert all(torch.equal(a["emb"][~a["mask"]],b["emb"][~b["mask"]]) for a,b in zip(x,y,strict=True))
        yield x,y,[meta[i] for i in ids],base


def init_omni():
    gpu=p.gpu_preflight()
    manifest=json.loads((routing.parent.ROOT/"runtime_recover.json").read_text())
    hashes={f.name:p.sha(f) for f in sorted(support.MODEL.glob("model-*.safetensors"))}
    assert manifest["revision"]==support.REVISION and hashes==manifest["weights"]
    p.gpu_preflight()
    torch.manual_seed(2321214)
    torch.backends.cuda.matmul.allow_tf32=False
    study=support.Study()
    return gpu,hashes,study


@torch.inference_mode()
def main():
    gpu,hashes,study=init_omni()
    route=routing.Routes(study)
    run=ROOT/"omni"
    run.mkdir()
    dev=next(ROOT.parent.glob("v208_*"))
    support.write(run/"runtime.json",dict(gpu=gpu,weights=hashes,revision=support.REVISION,host=platform.node(),
                  code=p.sha(Path(__file__)), seed=2321214,plan=p.sha(ROOT/"PLAN.md"),depth=len(route.index),
                  manifests={k:p.sha(d/"manifest.json") for k,d in (("dev",dev),("heldout",p.MATERIAL))}))
    windows={j:list(range(j,j+5)) for j in (4,9,14,19,24)}
    accumulated={j:[] for j in windows}
    for split,material in (("dev",dev),("heldout",p.MATERIAL)):
        if split=="heldout":
            scores={j:float(np.mean(v)) for j,v in accumulated.items()}
            selected=min(scores,key=scores.get)
            windows={selected:windows[selected]}
            support.write(run/"selection.json",dict(window=windows[selected],dev_scores=scores,timestamp=time.time()))
        out=run/split
        out.mkdir()
        for i,(batch,meta) in enumerate(shared.task_pairs(material,"single")):
            tick=time.monotonic()
            rows,checks,native=[],[],[]
            for x,y,t,c in partitions_omni(study,batch,meta,i==0):
                with route.installed():
                    X,Y=[route.run(z,"capture") for z in (x,y)]
                    if c is not None:
                        native.append(dict(max_error=float((c[:,study.ids]-X[0]).abs().max()),
                                           matching_top=int((c.argmax(1)==X[1]).sum()),n=len(x)))
                    for label,clean in (("X",X),("Y",Y)):
                        rows.extend(dict(v,arm=label,start=-1) for v in shared.v226.row_output(clean,t,study.runner.proc.tokenizer))
                    routing.MID=set(range(len(route.index)))
                    checks.append(dict(Y=routing.parent.compare(Y,route.run(x,"route",X[2],Y[2],"all"),0.),
                                       X=routing.parent.compare(X,route.run(x,"route",X[2],Y[2],"none"),0.)))
                    for j,window in windows.items():
                        routing.MID=set(window)
                        for arm in shared.v226.ARMS:
                            block=shared.v226.row_output(route.run(x,"route",X[2],Y[2],arm),t,study.runner.proc.tokenizer)
                            rows.extend(dict(v,arm=arm,start=j) for v in block)
            if split=="dev":
                for j in windows:
                    accumulated[j].append(shared.v226.score([v for v in rows if v["arm"]=="after_audio" and v["start"]==j]))
            support.write(out/f"{i:02}.json",dict(rows=rows,checks=checks,native=native))
            print(split,i,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    main()
