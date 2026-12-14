"""Compare audio routing in three decoder families on matched lexical tasks."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import transformers

ROOT=Path(__file__).resolve().parent
path=next(ROOT.parent.glob("v226_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("voxtral_route_experiment",path)
v226=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v226)
p,words,routing=v226.p,v226.words,v226.routing
support=routing.parent.v182
AF3=words.AF3


def task_pairs(material, task):
    if task=="pair":
        yield from v226.pairs(material)
        return
    sources=json.loads((material/"manifest.json").read_text())["items"]
    for i,(first, second) in enumerate(zip(sources[::2],sources[1::2],strict=True)):
        assert first["transcript"]!=second["transcript"] and first["speaker"]!=second["speaker"]
        refs=[s["bank"]["0"]["wav"][0] for s in (first,second)]
        paths=[material/"audio"/r["file"] for r in refs]
        assert all(p.sha(path)==ref["sha"] for path,ref in zip(paths,refs,strict=True))
        opts=[v["transcript"] for v in (first,second)]
        rows=[dict(source=f"{i:02}",order=o,mapping=m,options=opts)
              for o,m in itertools.product(range(2),repeat=2)]
        yield [(r,[paths[r["order"]]]) for r in rows],rows


def task_input(proc,model,task,batch):
    if task=="pair":
        return words.inputs(proc,model,batch)
    text=[]
    for r,_ in batch:
        a,b=r["options"][::(-1 if r["mapping"] else 1)]
        text.append(f"Which phrase is spoken in the recording?\nA: {a}\nB: {b}\nAnswer with A or B.\n")
    if model=="qwen2_audio":
        template=f"<|im_start|>user\nRecording: {p.AUDIO}\n"
        return proc(text=[template+t+p.SUFFIX for t in text],
                    audio=[p.qwen_wave(a[0]) for _,a in batch],sampling_rate=16000,
                    return_tensors="pt",padding=True)
    conv=[[dict(role="user",content=[dict(type="audio",path=str(v[0])),dict(type="text",text=t)])]
          for (_,v),t in zip(batch,text,strict=True)]
    if model=="audio_flamingo3":
        template=proc.tokenizer.apply_chat_template(conv,tokenize=False,add_generation_prompt=True)
        result=proc(text=template,audio=[p.qwen_wave(a[0]) for _,a in batch],sampling_rate=16000,
                    return_tensors="pt",text_kwargs={"padding":True},audio_kwargs={"padding":"max_length"})
        result["input_features"]=result["input_features"].bfloat16()
        return result
    return proc.apply_chat_template(conv,tokenize=True,return_dict=True,return_tensors="pt",padding=True)


def convert(net,bundle,model,task,capture_native):
    audio_id=next(getattr(net.config,k) for k in ("audio_token_index","audio_token_id") if hasattr(net.config,k))
    mask=bundle.input_ids.cpu()==audio_id
    assert (mask & ~mask.roll(1,1)).sum(1).eq(2 if task=="pair" else 1).all()
    if "attention_mask" in bundle:
        assert bundle.attention_mask.all()
    saved={}
    def hook(_module,_args,kw):
        saved["emb"]=kw["inputs_embeds"].detach().clone().cpu()
        if kw.get("attention_mask") is not None:
            assert kw["attention_mask"].all()
        if not capture_native:
            raise v226.Captured
    handle=net.language_model.register_forward_pre_hook(hook,with_kwargs=True)
    actual=None
    try:
        actual=net(**bundle.to("cuda"),use_cache=False).logits[:,-1].float().cpu()
    except v226.Captured:
        pass
    finally:
        handle.remove()
    rows=[dict(emb=row,pos=torch.arange(len(row)),ids=i,mask=m,active=torch.ones_like(m))
          for row,i,m in zip(saved["emb"],bundle.input_ids.cpu(),mask,strict=True)]
    return rows,actual


def run_batch(route,net,proc,model,task,batch,meta,windows,check_native):
    candidate=task_input(proc,model,task,batch)
    can_batch=bool(candidate.get("attention_mask",torch.tensor(True)).all())
    chunks=[list(range(4))] if can_batch else [[0,2],[1,3]]
    output, checks,native_log=[],[],[]
    for indexes in chunks:
        m=[meta[i] for i in indexes]
        inputs=candidate if can_batch else task_input(proc,model,task,[batch[i] for i in indexes])
        x,original=convert(net,inputs,model,task,check_native)
        y=[x[indexes.index(i^2)] for i in indexes]
        for left,right in zip(x,y,strict=True):
            assert all(torch.equal(left[k],right[k]) for k in ("ids","mask","active","pos"))
            assert torch.equal(left["emb"][~left["mask"]],right["emb"][~right["mask"]])
        with route.installed():
            clean_x,clean_y=[route.run(states,"capture") for states in (x,y)]
            if original is not None:
                vals=original[:,route.study.ids]
                native_log.append(dict(max_error=float((vals-clean_x[0]).abs().max()),
                                      matching_top=int((original.argmax(1)==clean_x[1]).sum()),n=len(x)))
            for label, clean in (("X",clean_x),("Y",clean_y)):
                output.extend(dict(r,arm=label,start=-1) for r in v226.row_output(clean,m,proc.tokenizer))
            routing.MID=set(range(len(route.index)))
            full=route.run(x,"route",clean_x[2],clean_y[2],"all")
            control=route.run(x,"route",clean_x[2],clean_y[2],"none")
            checks.append(dict(Y=routing.parent.compare(clean_y,full,0.),
                               X=routing.parent.compare(clean_x,control,0.)))
            for start,window in windows.items():
                routing.MID=set(window)
                for arm in v226.ARMS:
                    result=route.run(x,"route",clean_x[2],clean_y[2],arm)
                    output.extend(dict(r,arm=arm,start=start) for r in v226.row_output(result,m,proc.tokenizer))
    return dict(rows=output,checks=checks,native=native_log)


@torch.inference_mode()
def main(root, model, task):
    gpu=p.gpu_preflight()
    if model=="audio_flamingo3":
        from transformers import AudioFlamingo3ForConditionalGeneration
        folder,revision,cls=AF3,words.REV,AudioFlamingo3ForConditionalGeneration
    else:
        folder,revision,cls=p.MODELS[model]
    weights={f.name:p.sha(f) for f in sorted(folder.glob("model-*.safetensors"))}
    expected=json.loads((words.ROOT/model/"runtime.json").read_text())
    assert expected["weights"]==weights and expected["revision"]==revision
    p.gpu_preflight()
    seed=2271214 if task=="pair" else 2281214
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    proc=p.AutoProcessor.from_pretrained(folder,local_files_only=True)
    proc.tokenizer.padding_side="left"
    net=cls.from_pretrained(folder,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    label,_=p.label_ids(proc.tokenizer,model)
    route=routing.Routes(v226.DecoderRunner(net,[label[k][0] for k in ("A","B")]))
    depth=len(route.index)
    windows={a:list(range(a,a+5)) for a in (4,9,14,19,min(24,depth-5))}
    run=root/model
    run.mkdir()
    dev=next(root.parent.glob("v208_*"))
    support.write(run/"runtime.json",dict(gpu=gpu,seed=seed,host=platform.node(),model=model,revision=revision,
        weights=weights,code=p.sha(Path(__file__)),plan=p.sha(root/"PLAN.md"),depth=depth,transformers=transformers.__version__,
        manifests={k:p.sha(m/"manifest.json") for k,m in (("dev",dev),("heldout",p.MATERIAL))},task=task,windows=windows))
    accumulated={i:[] for i in windows}
    for split, material in (("dev",dev),("heldout",p.MATERIAL)):
        if split=="heldout":
            dev_scores={k:float(np.mean(v)) for k,v in accumulated.items()}
            winner=min(dev_scores,key=dev_scores.get)
            windows={winner:windows[winner]}
            support.write(run/"selection.json",dict(window=windows[winner],dev_scores=dev_scores,timestamp=time.time()))
        dest=run/split
        dest.mkdir()
        for batchno,(batch,meta) in enumerate(task_pairs(material,task)):
            tick=time.monotonic()
            result=run_batch(route,net,proc,model,task,batch,meta,windows,batchno==0)
            if split=="dev":
                for start in windows:
                    accumulated[start].append(v226.score([r for r in result["rows"] if r["arm"]=="after_audio" and r["start"]==start]))
            support.write(dest/f"{batchno:02}.json",result)
            print(split,batchno,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("model",choices=("qwen2_audio","voxtral","audio_flamingo3"))
    parser.add_argument("task",choices=("pair","single"))
    args=parser.parse_args()
    main(args.root.resolve(),args.model,args.task)
