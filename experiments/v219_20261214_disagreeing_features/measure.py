"""Seal predictions for conflicting acoustic features before joint forwards."""
import importlib.util
from itertools import product
import json
from pathlib import Path
import platform
import time

import torch

ROOT=Path(__file__).resolve().parent
p218=next(ROOT.parent.glob("v218_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("feature_task_parent",p218)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
base,support=p.base,p.support
audio=p.p.audio
SOLO=(("X","X"), *((k,"X") for k in "PRY"), *(("X", k) for k in "PRY"))
JOINT=tuple(product("PRY",repeat=2))


def span_positions(study,case,task,mapping):
    tok=study.runner.proc.tokenizer
    question=support.TEST[task]
    prompt=support.prompt(question,mapping)
    enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
    start=prompt.index(question)
    split=prompt.index("A: ",start)
    stop=prompt.index("Answer with",split)
    labels={"question":[], "mapping":[]}
    cursor=0
    for i,(token,is_audio) in enumerate(zip(case["ids"].tolist(),case["mask"].tolist())):
        if i and is_audio and bool(case["mask"][i-1]):
            continue
        assert enc.input_ids[cursor]==token
        a,b=enc.offset_mapping[cursor]
        cursor+=1
        for label,x,y in (("question",start,split),("mapping",split,stop)):
            overlap=max(0,min(b,y)-max(a,x))
            if overlap and 2*overlap>=b-a:
                labels[label].append(i)
                break
    assert cursor==len(enc.input_ids) and all(labels.values())
    return labels


@torch.no_grad()
def main():
    gpu=support.ensure_gpu_idle()
    model=json.loads((base.ROOT/"runtime_recover.json").read_text())
    assert model["revision"]==support.REVISION
    assert model["weights"]=={p.name:support.path_sha(p) for p in support.MODEL.glob("*.safetensors")}
    support.ensure_gpu_idle()
    torch.manual_seed(2191214)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    study=support.Study()
    route=audio.Mixed(study)
    sources,_=p.p.parent.heldout.sources()
    support.write(ROOT/"runtime.json",dict(gpu=gpu,host=platform.node(),model=model,seed=2191214,
        code=support.path_sha(Path(__file__)),parent=support.path_sha(p218),plan=support.path_sha(ROOT/"PLAN.md"),
        manifest_sha=support.path_sha(base.PARENT/"manifest.json"),sources=sources))
    held=[]
    predictions=[]
    solo=[]
    diagonal=[]
    for start in range(0,len(sources),2):
        input_groups,meta=p.prepare(study,sources[start:start+2])
        with route.installed():
            for task,cases in input_groups.items():
                assert all(torch.equal(cases["X"][i][k],cases[w][i][k]) for w in "PRY"
                           for i in range(len(meta)) for k in ("ids","mask","pos","active"))
                spans=[span_positions(study,item,task,m["mapping"]) for item,m in zip(cases["X"],meta,strict=True)]
                assert all(x==spans[0] for x in spans)
                clean={world:route.run_positions(items,None,None,[],"capture") for world,items in cases.items()}
                banks={k:v[2] for k,v in clean.items()}
                banks[0]=banks["X"]
                vals={}
                for a,b in SOLO:
                    got=route.mixed(cases["X"],banks,spans[0],0 if a=="X" else a,0 if b=="X" else b)
                    if a==b=="X":
                        base.compare(clean["X"],got,0.)
                    vals[a,b]=got[0]
                    for m,ll,top in zip(meta,got[0].tolist(),got[1].tolist(),strict=True):
                        solo.append(dict(m,task=task,q=a,m=b,logits=ll,top=top))
                for a,b in JOINT:
                    ds=[r[:,0]-r[:,1] for r in (vals["X","X"],vals[a,"X"],vals["X",b])]
                    for m, (x,u,v) in zip(meta,zip(*(z.tolist() for z in ds)),strict=True):
                        predictions.append(dict(m,task=task,q=a,m=b,pred=u+v-x,
                            strongest=u if abs(u-x)>=abs(v-x) else v,base=x))
                held.append((cases["X"],meta,task,spans[0],audio.cpu(banks)))
        print("solo",start//2,flush=True)
    base.jsonl(ROOT/"solo.jsonl",solo)
    base.jsonl(ROOT/"predictions.jsonl",predictions)
    support.write(ROOT/"seal.json",dict(timestamp=time.time(),solo_sha=support.path_sha(ROOT/"solo.jsonl"),
                                      pred_sha=support.path_sha(ROOT/"predictions.jsonl")))
    out=ROOT/"joint"
    out.mkdir()
    for n,(states,meta,task,spans,cpu_banks) in enumerate(held):
        rows=[]
        banks=audio.cuda(cpu_banks)
        with route.installed():
            for a,b in JOINT:
                got=route.mixed(states,banks,spans,a,b)
                if a==b:
                    ref=route.run_positions(states,banks["X"],banks[a],spans["question"]+spans["mapping"])
                    diagonal.append(base.compare(ref,got,0.))
                for m,ll,top in zip(meta,got[0].tolist(),got[1].tolist(),strict=True):
                    rows.append(dict(m,task=task,q=a,m=b,logits=ll,top=top))
        base.jsonl(out/f"{n:03}.jsonl",rows)
        print("joint",n,flush=True)
    support.write(ROOT/"audit.json",dict(time=time.time(),diagonal=diagonal))


if __name__=="__main__":
    main()
