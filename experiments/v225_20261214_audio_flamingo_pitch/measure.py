"""Evaluate AF3 and test two-audio text matching across candidate models."""
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import transformers

ROOT=Path(__file__).resolve().parent
helper=next(ROOT.parent.glob("v224_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("cross_model_gate",helper)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
REV="7d4bae64ee29878af6504ae6f6bb3e40492838ad"
AF3=p.CACHED/"lalm_reasoning/af3_7d4bae6/model"


def word_cases(sources):
    for number,(first,second) in enumerate(zip(sources[::2],sources[1::2],strict=True)):
        assert first["speaker"]!=second["speaker"] and first["transcript"]!=second["transcript"]
        refs=[item["bank"]["0"]["wav"][0] for item in (first,second)]
        paths=[p.MATERIAL/"audio"/ref["file"] for ref in refs]
        assert all(p.sha(path)==ref["sha"] for path,ref in zip(paths,refs,strict=True))
        for order,mapping in itertools.product(range(2),repeat=2):
            yield (dict(source=f"pair{number:02}", order=order, mapping=mapping, level=0,
                        phrase=first["transcript"]), paths[::-1] if order else paths)


def text(meta):
    normal=p.text(meta["mapping"])
    if "phrase" not in meta:
        return normal
    return normal.replace(p.QUESTION,f'Which recording contains the words "{meta["phrase"]}"?')


def inputs(proc,model,batch):
    if model=="qwen2_audio":
        prefix=f"<|im_start|>user\nFirst recording: {p.AUDIO}\nSecond recording: {p.AUDIO}\n"
        prompts=[prefix+text(meta)+p.SUFFIX for meta,_ in batch]
        return proc(text=prompts,audio=[p.qwen_wave(f) for _,pairs in batch for f in pairs],
                    sampling_rate=16000,return_tensors="pt",padding=True)
    if model=="audio_flamingo3":
        convs=[[dict(role="user",content=[dict(type="audio"),
            dict(type="text",text="The first recording is before the pause, and the second is after the pause.\n"+text(meta))])]
            for meta,_ in batch]
        prompts=proc.tokenizer.apply_chat_template(convs,tokenize=False,add_generation_prompt=True)
        waves=[np.concatenate([p.qwen_wave(a),np.zeros(6400,dtype=np.float32),p.qwen_wave(b)]) for _,(a,b) in batch]
        return proc(text=prompts,audio=waves,sampling_rate=16000,return_tensors="pt",
                    text_kwargs={"padding":True},audio_kwargs={"padding":"max_length"})
    convs=[[dict(role="user",content=[dict(type="text",text="First recording: "),
          dict(type="audio",path=str(a)),dict(type="text",text="\nSecond recording: "),
          dict(type="audio",path=str(b)),dict(type="text",text="\n"+text(meta))])]
          for meta,(a,b) in batch]
    return proc.apply_chat_template(convs,tokenize=True,return_dict=True,return_tensors="pt",padding=True)


@torch.inference_mode()
def main(model):
    preflight=p.gpu_preflight()
    if model=="audio_flamingo3":
        from transformers import AudioFlamingo3ForConditionalGeneration
        folder,revision,cls=AF3,REV,AudioFlamingo3ForConditionalGeneration
    else:
        folder,revision,cls=p.MODELS[model]
    shards=sorted(folder.glob("model-*.safetensors"))
    assert shards
    hashes={file.name:p.sha(file) for file in shards}
    p.gpu_preflight()
    torch.manual_seed(2251214)
    torch.backends.cuda.matmul.allow_tf32=False
    proc=p.AutoProcessor.from_pretrained(folder,local_files_only=True)
    proc.tokenizer.padding_side="left"
    net=cls.from_pretrained(folder,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    audio_id=next(getattr(net.config,k) for k in ("audio_token_index","audio_token_id") if hasattr(net.config,k))
    ids,variants=p.label_ids(proc.tokenizer,model)
    manifest=p.MATERIAL/"manifest.json"
    sources=json.loads(manifest.read_text())["items"]
    schedule=list(word_cases(sources))
    if model=="audio_flamingo3":
        schedule+=list(p.cases(sources,(-500,500)))
    run=ROOT/model
    run.mkdir()
    with (run/"runtime.json").open("x") as f:
        json.dump(dict(gpu=preflight,host=platform.node(),model=model,revision=revision,weights=hashes,
            labels=ids,variants=variants,audio_id=audio_id,layers=net.config.text_config.num_hidden_layers,
            torch=torch.__version__,transformers=transformers.__version__,seed=2251214,
            manifest_sha=p.sha(manifest),code_sha=p.sha(Path(__file__)),plan_sha=p.sha(ROOT/"PLAN.md")),f,indent=2)
    with (run/"predictions.jsonl").open("x") as f:
        for off in range(0,len(schedule),4):
            start=time.monotonic()
            batch=schedule[off:off+4]
            bundle=inputs(proc,model,batch).to("cuda")
            if "attention_mask" in bundle:
                assert bundle["attention_mask"][:,-1].all()
            mask=bundle["input_ids"]==audio_id
            spans=(mask & ~mask.roll(1,1)).sum(1)
            expected_spans = 1 if model=="audio_flamingo3" else 2
            assert (spans==expected_spans).all(), (spans,bundle["input_ids"].shape)
            if model=="audio_flamingo3":
                bundle["input_features"]=bundle["input_features"].to(torch.bfloat16)
            scores=net(**bundle,use_cache=False).logits[:,-1].float()
            for i,(meta,_) in enumerate(batch):
                row=scores[i]
                top=proc.tokenizer.decode([int(row.argmax())]).strip()
                scores_ab=[row[ids[k][0]].item() for k in ("A","B")]
                pooled=[row[variants[k]].logsumexp(0).item() for k in ("A","B")]
                f.write(json.dumps(dict(meta,logits=scores_ab,pooled=pooled,top=top,audio_tokens=int(mask[i].sum())))+"\n")
            f.flush()
            if off%32==0:
                print(off,len(schedule),round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
