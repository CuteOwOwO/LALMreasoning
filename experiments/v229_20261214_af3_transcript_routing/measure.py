"""Read AF3 lexical evidence at the first diverging transcription token."""
import importlib.util
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from transformers import AudioFlamingo3ForConditionalGeneration

ROOT=Path(__file__).resolve().parent
path=next(ROOT.parent.glob("v227_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("candidate_routing",path)
p227=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p227)
p,routing,v226,support=p227.p,p227.routing,p227.v226,p227.support
PREFIX='The spoken content of the audio is "'


def leading_tokens(proc, text, options):
    tok=proc.tokenizer
    base=tok.encode(text,add_special_tokens=False)
    tokens=[tok.encode(text+PREFIX+phrase.capitalize()+'"',add_special_tokens=False) for phrase in options]
    assert all(seq[:len(base)]==base for seq in tokens)
    common=next(i for i,(a,b) in enumerate(zip(*tokens)) if a!=b)
    assert common>=len(base)
    return tokens[0][len(base):common],[t[common] for t in tokens]


def prepare(proc,batch):
    conv=[[dict(role="user",content=[dict(type="audio"),dict(type="text",text="Transcribe the input speech.")])]]
    txt=proc.tokenizer.apply_chat_template(conv,tokenize=False,add_generation_prompt=True)[0]
    chunks=[a for a in batch if a[0]["mapping"]==0]
    meta=[v[0] for v in chunks]
    assert meta[0]["options"]==meta[1]["options"]
    extension,candidates=leading_tokens(proc,txt,meta[0]["options"])
    bundle=proc(text=[txt]*2,audio=[p.qwen_wave(f[0]) for _,f in chunks],sampling_rate=16000,
                return_tensors="pt",text_kwargs={"padding":True},audio_kwargs={"padding":"max_length"})
    ext=torch.tensor([extension]*2,dtype=torch.long)
    for key,tail in (("input_ids",ext),("attention_mask",torch.ones_like(ext))):
        bundle[key]=torch.cat([bundle[key],tail],dim=1)
    bundle["input_features"]=bundle["input_features"].bfloat16()
    return bundle,meta,candidates


@torch.inference_mode()
def main():
    gpu=p.gpu_preflight()
    folder=p227.AF3
    revision=p227.words.REV
    weights={x.name:p.sha(x) for x in sorted(folder.glob("model-*.safetensors"))}
    expected=json.loads((p227.words.ROOT/"audio_flamingo3"/"runtime.json").read_text())
    assert expected["revision"]==revision and expected["weights"]==weights
    p.gpu_preflight()
    torch.manual_seed(2291214)
    torch.backends.cuda.matmul.allow_tf32=False
    proc=p.AutoProcessor.from_pretrained(folder,local_files_only=True)
    net=AudioFlamingo3ForConditionalGeneration.from_pretrained(folder,local_files_only=True,
              dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    reader=v226.DecoderRunner(net,[])
    route=routing.Routes(reader)
    depth=len(route.index)
    windows={start:list(range(start,start+5)) for start in (4,9,14,19,min(24,depth-5))}
    dev=next(ROOT.parent.glob("v208_*"))
    support.write(ROOT/"runtime.json",dict(gpu=gpu,host=platform.node(),seed=2291214,revision=revision,weights=weights,
        code=p.sha(Path(__file__)),plan=p.sha(ROOT/"PLAN.md"),transformers=p.transformers.__version__,
        manifests={k:p.sha(m/"manifest.json") for k,m in (("dev",dev),("heldout",p.MATERIAL))}))
    accumulated={k:[] for k in windows}
    for split,material in (("dev",dev),("heldout",p.MATERIAL)):
        if split=="heldout":
            dev_scores={k:float(np.mean(v)) for k,v in accumulated.items()}
            winner=min(dev_scores,key=dev_scores.get)
            windows={winner:windows[winner]}
            support.write(ROOT/"selection.json",dict(window=windows[winner],dev_scores=dev_scores,timestamp=time.time()))
        out=ROOT/split
        out.mkdir()
        for batchno,(batch,_) in enumerate(p227.task_pairs(material,"single")):
            tick=time.monotonic()
            inputs,meta,candidates=prepare(proc,batch)
            reader.ids=candidates
            x,native=p227.convert(net,inputs,"audio_flamingo3","single",batchno==0)
            y=x[::-1]
            assert torch.equal(x[0]["ids"],x[1]["ids"])
            assert torch.equal(x[0]["mask"],x[1]["mask"])
            assert torch.equal(x[0]["emb"][~x[0]["mask"]],x[1]["emb"][~x[1]["mask"]])
            with route.installed():
                clean,donor=[route.run(i,"capture") for i in (x,y)]
                if native is not None:
                    routing.parent.compare((native[:,candidates],native.argmax(1)),clean,0.)
                bank,alt=clean[2],donor[2]
                routing.MID=set(range(depth))
                checks={
                    "X":routing.parent.compare(clean,route.run(x,"route",bank,alt,"none"),0.),
                    "Y":routing.parent.compare(donor,route.run(x,"route",bank,alt,"all"),0.)}
                rows=[]
                def record(result,arm,start):
                    block=v226.row_output(result,meta,proc.tokenizer)
                    for r,w in zip(block,result[1].tolist(),strict=True):
                        rows.append(dict(r,arm=arm,start=start,top_id=w))
                    return block
                record(clean,"X",-1)
                record(donor,"Y",-1)
                for start, layers in windows.items():
                    routing.MID=set(layers)
                    for arm in v226.ARMS:
                        block=record(route.run(x,"route",bank,alt,arm),arm,start)
                        if split=="dev" and arm=="after_audio":
                            accumulated[start].append(v226.score(block))
            support.write(out/f"{batchno:02}.json",dict(rows=rows,checks=checks,candidate_ids=candidates,
                candidate_text=[proc.tokenizer.decode([k]) for k in candidates]))
            print(split,batchno,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    main()
