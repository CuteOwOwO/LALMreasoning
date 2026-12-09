import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer,Qwen2AudioForConditionalGeneration

HERE=Path(__file__).resolve().parent
V26=next(HERE.parent.glob("v026_*"))
import importlib.util
spec=importlib.util.spec_from_file_location("previous",V26/"run.py")
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
MODEL,sha,write,sphere=previous.MODEL,previous.sha,previous.write,previous.sphere
TRAIN=["Name the physical object represented here, using only its English name.",
       "Give the name of the tangible item. Respond with the noun alone."]
NAMING=["Which object is this? Reply with its name only.",
        "Identify this physical item in a single English word.",
        "What would someone call this object? Answer with a noun."]
# First alternative is keyed to kettle in every pair, counterbalanced below.
PROPERTIES=[
    ("Which task best fits the item?", "heating water", "striking a chisel"),
    ("Which result would you normally expect when the item is used?", "a hot drink can be prepared", "a peg can be driven into place"),
    ("Where would you most likely look for this item?", "beside a kitchen stove", "beside a woodworking bench"),
    ("Which action matches its usual operation?", "fill its container", "swing its head")]
def main():
    assert not (HERE/"trace.jsonl").exists()
    start=time.monotonic()
    gpu=subprocess.check_output(["nvidia-smi"],text=True)
    free,total=torch.cuda.mem_get_info()
    assert free>19.2*1024**3
    torch.cuda.set_per_process_memory_fraction(19*1024**3/total)
    torch.manual_seed(20261209)
    old=json.loads((V26/"runtime.json").read_text())
    assert old["artifact_hashes"]["points.npz"]==sha(V26/"points.npz")
    radius=old["radius"]
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    full=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
    lm=full.language_model.to("cuda").eval()
    del full
    lm.requires_grad_(False)
    embed=lm.get_input_embeddings()
    starts=torch.from_numpy(np.load(V26/"points.npz")["optimized"][[3,7]]).to("cuda")
    labels=["mallet","kettle","mallet","kettle"]
    keys=["s3_mallet","s3_kettle","s7_mallet","s7_kettle"]
    scale=radius/starts.shape[-1]**.5
    p=(starts.repeat_interleave(2,0)/scale).detach().requires_grad_(True)
    opt=torch.optim.Adam([p],lr=.06)
    eos=tok.convert_tokens_to_ids("<|im_end|>")
    def fmt(q,word=None):
        content="<|audio_bos|><|AUDIO|><|audio_eos|>" if word is None else f"The source is a {word}."
        raw=f"<|im_start|>user\n{content}\n{q}<|im_end|>\n<|im_start|>assistant\n"
        ids=tok(raw,add_special_tokens=False,return_tensors="pt").input_ids.to("cuda")
        return ids,embed(ids)
    slot=tok.convert_tokens_to_ids("<|AUDIO|>")
    def inject(ids,e,vs):
        ix=int((ids[0]==slot).nonzero().item())
        return torch.cat([e[:,:ix].expand(len(vs),-1,-1),vs[:,None,:].to(e.dtype),e[:,ix+1:].expand(len(vs),-1,-1)],1)
    seqs=[tok.encode(w,add_special_tokens=False)+[eos] for w in labels]
    length=max(map(len,seqs))
    targets=torch.tensor([s+[tok.pad_token_id]*(length-len(s)) for s in seqs],device="cuda")
    valid=torch.arange(length,device="cuda")[None,:]<torch.tensor(list(map(len,seqs)),device="cuda")[:,None]
    suffix=embed(targets[:,:-1])
    meta=dict(model=str(MODEL),seed=20261209,torch=torch.__version__,transformers=transformers.__version__,
              gpu=gpu,host=socket.gethostname(),device=os.environ["CUDA_VISIBLE_DEVICES"],radius=radius,
              hashes={str(f):sha(f) for f in [V26/"points.npz",V26/"run.py",HERE/"protocol.md",HERE/"run.py",HERE/"score.py",MODEL/"tokenizer.json"]})
    write(HERE/"runtime.json",meta)
    with (HERE/"trace.jsonl").open("x") as out:
        for step in range(49):
            opt.zero_grad(set_to_none=True)
            values=[]
            for q in TRAIN:
                ids,e=fmt(q)
                seq=torch.cat([inject(ids,e,p*scale),suffix],dim=1)
                logits=lm(inputs_embeds=seq,use_cache=False,logits_to_keep=length).logits.float()
                loss=torch.nn.functional.cross_entropy(logits.transpose(1,2),targets,reduction="none")
                row=(loss*valid).sum(1)/valid.sum(1)
                values.append(row.detach().tolist())
                if step<48:(row.mean()/len(TRAIN)).backward()
            out.write(json.dumps(dict(step=step,nll=values))+"\n")
            if step<48:
                assert torch.isfinite(p.grad).all()
                opt.step()
                with torch.no_grad():p.copy_(sphere(p))
    with torch.no_grad():
        tuned=p*scale
        np.savez(HERE/"points.npz",**dict(zip(keys,tuned.cpu().numpy())))
        soft_keys=keys+["s3_initial","s7_initial","zero"]
        soft=torch.cat([tuned,starts,torch.zeros_like(starts[:1])])
        all_q=[(q,None,None) for q in NAMING]
        for stem,k,m in PROPERTIES:
            for a,b,gk,gm in [(k,m,"A","B"),(m,k,"B","A")]:
                all_q.append((f"{stem} (A) {a} (B) {b}. Answer with the option letter only.",gk,gm))
        with (HERE/"responses.jsonl").open("x") as out:
            for j,(q,gk,gm) in enumerate(all_q):
                for word in [None,"kettle","mallet"]:
                    ids,e=fmt(q,word)
                    names=soft_keys if word is None else ["text_"+word]
                    batch=inject(ids,e,soft) if word is None else e
                    ids=ids.expand(len(names),-1)
                    generated=lm.generate(input_ids=ids,inputs_embeds=batch,attention_mask=torch.ones_like(ids),
                        do_sample=False,max_new_tokens=24,eos_token_id=[eos,tok.eos_token_id],pad_token_id=tok.pad_token_id)
                    for arm,seq in zip(names,generated[:,ids.shape[1]:]):
                        out.write(json.dumps(dict(arm=arm,question=j,prompt=q,kettle=gk,mallet=gm,
                            reply=tok.decode(seq,skip_special_tokens=True).strip(),tokens=seq.tolist()))+"\n")
    meta.update(status="complete",seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                artifact_hashes={p:sha(HERE/p) for p in ["points.npz","responses.jsonl","trace.jsonl"]})
    write(HERE/"runtime.json",meta)
if __name__=="__main__":main()
