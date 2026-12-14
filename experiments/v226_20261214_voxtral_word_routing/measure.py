"""Check text-mediated audio routing on a different decoder family."""
import importlib.util
import json
from pathlib import Path
import platform
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent


def load(version,file,name):
    target=next(ROOT.parent.glob(f"{version}_*"))/file
    spec=importlib.util.spec_from_file_location(name,target)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


words=load("v225","measure.py","word_matching_runner")
routing=load("v203","measure.py","answer_audio_routing")
p=words.p
ARMS=("all","answer","after_audio")
WINDOWS={i:list(range(i,i+5)) for i in (4,9,14,19,24)}


class Captured(Exception):
    """Terminate the acoustic forward once the decoder inputs are ready."""


class DecoderRunner:
    def __init__(self,model,ids):
        self.causal=model.language_model
        self.reader=self.causal.model
        self.ids=ids

    def logits(self,items,full=True):
        emb=torch.stack([pair[0] for pair in items]).cuda()
        return self.causal(inputs_embeds=emb,use_cache=False,logits_to_keep=1).logits[:,-1].float()


def convert(net,processor,batch):
    bundle=words.inputs(processor,"voxtral",batch).to("cuda")
    assert bundle.attention_mask.all()
    mask=bundle.input_ids==net.config.audio_token_id
    assert (mask & ~mask.roll(1,1)).sum(1).eq(2).all()
    saved={}
    def grab(module,args,kw):
        saved["emb"]=kw["inputs_embeds"].detach().clone().cpu()
        if kw["attention_mask"] is not None:
            assert kw["attention_mask"].all()
        raise Captured
    handle=net.language_model.register_forward_pre_hook(grab,with_kwargs=True)
    try:
        net(**bundle,use_cache=False)
    except Captured:
        pass
    finally:
        handle.remove()
    ids=bundle.input_ids.cpu()
    mask=mask.cpu()
    return [dict(emb=row,pos=torch.arange(len(row)),mask=m,ids=t,active=torch.ones_like(m))
            for row,m,t in zip(saved["emb"],mask,ids,strict=True)]


def pairs(material):
    sources=json.loads((material/"manifest.json").read_text())["items"]
    for i,(first,second) in enumerate(zip(sources[::2],sources[1::2],strict=True)):
        assert first["transcript"]!=second["transcript"] and first["speaker"]!=second["speaker"]
        refs=[v["bank"]["0"]["wav"][0] for v in (first,second)]
        paths=[material/"audio"/a["file"] for a in refs]
        assert all(p.sha(path)==r["sha"] for path,r in zip(paths,refs,strict=True))
        question=[dict(source=f"{i:02}",order=o,mapping=m,phrase=first["transcript"])
                  for o in (0,1) for m in (0,1)]
        yield [(r,paths[::-1] if r["order"] else paths) for r in question],question


def score(rows):
    return float(np.mean([(r["logits"][0]-r["logits"][1])*(-1)**(r["order"]+r["mapping"]) for r in rows]))


def row_output(result,meta,token):
    return [dict(m,logits=l,top=token.decode([a]).strip())
            for m,l,a in zip(meta,result[0].tolist(),result[1].tolist(),strict=True)]


@torch.inference_mode()
def main():
    gpu=p.gpu_preflight()
    folder,rev,cls=p.MODELS["voxtral"]
    hashes={f.name:p.sha(f) for f in sorted(folder.glob("model-*.safetensors"))}
    expected=json.loads((words.ROOT/"voxtral"/"runtime.json").read_text())
    assert expected["weights"]==hashes and expected["revision"]==rev
    p.gpu_preflight()
    torch.manual_seed(2261214)
    torch.backends.cuda.matmul.allow_tf32=False
    proc=p.AutoProcessor.from_pretrained(folder,local_files_only=True)
    proc.tokenizer.padding_side="left"
    net=cls.from_pretrained(folder,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    labeled,_=p.label_ids(proc.tokenizer,"voxtral")
    stub=DecoderRunner(net,[labeled[k][0] for k in ("A","B")])
    route=routing.Routes(stub)
    dev=next(ROOT.parent.glob("v208_*"))
    support=routing.parent.v182
    support.write(ROOT/"runtime.json",dict(gpu=gpu,host=platform.node(),seed=2261214,model=rev,weights=hashes,
       code=p.sha(Path(__file__)),plan=p.sha(ROOT/"PLAN.md"),transformers=p.transformers.__version__,
       depth=len(route.index),input_sha={k:p.sha(v/"manifest.json") for k,v in (("dev",dev),("heldout",p.MATERIAL))}))
    for split,material in (("dev",dev),("heldout",p.MATERIAL)):
        if split=="dev":
            windows=WINDOWS
            accumulated={a:[] for a in windows}
        else:
            starts=min(accumulated,key=lambda a:np.mean(accumulated[a]))
            windows={starts:WINDOWS[starts]}
            support.write(ROOT/"selection.json",dict(start=starts, dev_scores={k:float(np.mean(v)) for k,v in accumulated.items()},
                                                     selection_time=time.time()))
        out=ROOT/split
        out.mkdir()
        for batch,meta in pairs(material):
            now=time.monotonic()
            x=convert(net,proc,batch)
            y=[x[i] for i in (2,3,0,1)]
            for v,q in zip(x,y,strict=True):
                assert torch.equal(v["ids"],q["ids"]) and torch.equal(v["mask"],q["mask"])
                assert torch.equal(v["emb"][~v["mask"]],q["emb"][~q["mask"]])
            with route.installed():
                clean_x,clean_y=[route.run(z,"capture") for z in (x,y)]
                rows=[]
                for label, clean in (("X",clean_x),("Y",clean_y)):
                    rows.extend(dict(r,arm=label,start=-1) for r in row_output(clean,meta,proc.tokenizer))
                routing.MID=set(range(len(route.index)))
                full=route.run(x,"route",clean_x[2],clean_y[2],"all")
                checks={"Y":routing.parent.compare(clean_y,full,0.)}
                checks["X"]=routing.parent.compare(clean_x,route.run(x,"route",clean_x[2],clean_y[2]),0.)
                for start,window in windows.items():
                    routing.MID=set(window)
                    for label in ARMS:
                        got=route.run(x,"route",clean_x[2],clean_y[2],label)
                        block=row_output(got,meta,proc.tokenizer)
                        if split=="dev" and label=="after_audio":
                            accumulated[start].append(score(block))
                        rows.extend(dict(r,arm=label,start=start) for r in block)
            support.write(out/f"{meta[0]['source']}.json",dict(rows=rows,checks=checks))
            print(split,meta[0]["source"],round(time.monotonic()-now,2),flush=True)


if __name__=="__main__":
    main()
