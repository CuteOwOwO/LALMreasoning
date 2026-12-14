"""Evaluate two frozen audio architectures on the committed v209 pitch stimuli."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import wave

import numpy as np
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration, VoxtralForConditionalGeneration

ROOT = Path(__file__).resolve().parent
MATERIAL = next(ROOT.parent.glob("v209_*"))
CACHED = Path("/mnt/local/i_Angus")
QWEN = "0a095220c30b7b31434169c3086508ef3ea5bf0a"
VOXTRAL = "3060fe34b35ba5d44202ce9ff3c097642914f8f3"
MODELS = {
    "qwen2_audio": (CACHED / "hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots" / QWEN,
                    QWEN, Qwen2AudioForConditionalGeneration),
    "voxtral": (CACHED / "lalm_reasoning/voxtral_3060fe3/model", VOXTRAL, VoxtralForConditionalGeneration),
}
QUESTION = "In which clip does the voice sound higher in pitch?"
AUDIO = "<|audio_bos|><|AUDIO|><|audio_eos|>"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
        return h.hexdigest()


def gpu_preflight():
    index = os.environ["CUDA_VISIBLE_DEVICES"]
    line = subprocess.check_output(["nvidia-smi", "-i", index,
        "--query-gpu=uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],text=True).strip()
    gpu, name, memory, util = line.split(", ")
    assert int(memory)<100 and int(util)<10, line
    return dict(index=index, uuid=gpu, name=name, memory_mib=int(memory), utilization=int(util))


def cases(sources, levels):
    for source in sources:
        for order, mapping, level in itertools.product(range(2), range(2), levels):
            references = source["bank"][str(level)]["wav"]
            references = references[::-1] if order else references
            filenames = [MATERIAL / "audio" / ref["file"] for ref in references]
            assert all(sha(p)==r["sha"] for p,r in zip(filenames,references,strict=True))
            yield dict(source=source["source"], order=order, mapping=mapping, level=level), filenames


def text(mapping):
    a,b = ("second","first") if mapping else ("first","second")
    return f"{QUESTION}\nA: {a} recording. B: {b} recording. Answer with A or B.\n"


def qwen_wave(path):
    with wave.open(str(path)) as handle:
        assert handle.getparams()[:3] == (1,2,16000)
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32)/32768.


def inputs(proc, model, batch):
    if model=="qwen2_audio":
        prefix=f"<|im_start|>user\nFirst recording: {AUDIO}\nSecond recording: {AUDIO}\n"
        prompts=[prefix+text(m["mapping"])+SUFFIX for m,_ in batch]
        waves=[qwen_wave(p) for _,files in batch for p in files]
        return proc(text=prompts,audio=waves,sampling_rate=16000,return_tensors="pt",padding=True)
    conversations=[]
    for meta,(a,b) in batch:
        conversations.append([dict(role="user",content=[
            dict(type="text",text="First recording: "),dict(type="audio",path=str(a)),
            dict(type="text",text="\nSecond recording: "),dict(type="audio",path=str(b)),
            dict(type="text",text="\n"+text(meta["mapping"]))])])
    return proc.apply_chat_template(conversations,tokenize=True,return_dict=True,return_tensors="pt",padding=True)


def label_ids(tok, model):
    canonical={}
    variants={}
    for label in ("A","B"):
        canonical[label]=tok.encode(label,add_special_tokens=False)
        assert len(canonical[label])==1, canonical
        ids=set(canonical[label])
        encoded=tok.encode(" "+label,add_special_tokens=False)
        if len(encoded)==1:
            ids.add(encoded[0])
        if model=="qwen2_audio":
            actual=tok.encode(SUFFIX+label,add_special_tokens=False)
            assert actual==tok.encode(SUFFIX,add_special_tokens=False)+canonical[label]
        assert all(tok.decode([i]).strip()==label for i in ids)
        variants[label]=sorted(ids)
    return canonical,variants


@torch.inference_mode()
def main(model, smoke):
    start = gpu_preflight()
    folder, revision, cls = MODELS[model]
    files=sorted(folder.glob("model*.safetensors"))
    assert files
    hashes={p.name:sha(p) for p in files}
    gpu_preflight()
    torch.manual_seed(2241214)
    torch.backends.cuda.matmul.allow_tf32=False
    proc=AutoProcessor.from_pretrained(folder,local_files_only=True)
    proc.tokenizer.padding_side="left"
    net=cls.from_pretrained(folder,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    audio_id=net.config.audio_token_index if model=="qwen2_audio" else net.config.audio_token_id
    canonical,variants=label_ids(proc.tokenizer,model)
    manifest=MATERIAL/"manifest.json"
    sources=json.loads(manifest.read_text())["items"]
    levels=(-500,500)
    output=ROOT/model if not smoke else ROOT/(model+"_smoke")
    output.mkdir()
    with (output/"runtime.json").open("x") as file:
        json.dump(dict(gpu=start,host=platform.node(),model=model,revision=revision,weights=hashes,seed=2241214,
                       torch=torch.__version__,transformers=transformers.__version__,labels=canonical,variants=variants,
                       layers=net.config.text_config.num_hidden_layers, audio_id=audio_id,
                       manifest_sha=sha(manifest),code_sha=sha(Path(__file__)),plan_sha=sha(ROOT/"PLAN.md")),file,indent=2)
    schedule=list(cases(sources[:1] if smoke else sources,levels))
    batchsize=4
    with (output/"predictions.jsonl").open("x") as file:
        for offset in range(0,len(schedule),batchsize):
            begin=time.monotonic()
            batch=schedule[offset:offset+batchsize]
            bundle=inputs(proc,model,batch).to("cuda")
            if "attention_mask" in bundle:
                assert bundle.attention_mask[:,-1].all()
            mask=bundle.input_ids==audio_id
            spans=(mask & ~mask.roll(1,dims=1)).sum(1)
            assert (spans==2).all(), (spans,mask.sum(1))
            logits=net(**bundle,use_cache=False).logits[:,-1].float()
            winners=logits.argmax(-1).tolist()
            for i,(meta,_) in enumerate(batch):
                row=logits[i]
                d=[row[canonical[k][0]].item() for k in ("A","B")]
                pool=[row[variants[k]].logsumexp(-1).item() for k in ("A","B")]
                top=proc.tokenizer.decode([winners[i]]).strip()
                file.write(json.dumps(dict(meta,logits=d,pooled=pool,top=top,audio_tokens=int(mask[i].sum())))+"\n")
            file.flush()
            if offset%32==0:
                print(offset,len(schedule),round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=MODELS)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    main(args.model,args.smoke)
