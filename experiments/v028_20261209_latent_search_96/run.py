"""Explore actual decoder inputs with a label-free, full-vocabulary objective."""
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time

import numpy as np
import torch
from transformers import AutoTokenizer,Qwen2AudioForConditionalGeneration
import transformers

HERE=Path(__file__).resolve().parent
MODEL=Path(json.loads(next(HERE.parent.glob("v006_*/config.json")).read_text())["model"])
SEED=20261209
N=8
TRAIN=[
    "What is making the sound? Reply with just one English noun, without an article.",
    "Identify the source of this input. Give a single English noun only."
]
TEST=[
    "Name the object or being represented here. Give just its name in one English word.",
    "What most likely produced this? Answer with one English noun and nothing else.",
    "If you had to label the source, which single English noun would you write?"
]
PROPERTY="What is one typical feature or use of the source? Give a short phrase without saying its name."


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,obj):
    p.write_text(json.dumps(obj,indent=2)+"\n")


def sphere(x):
    return x/x.norm(dim=-1,keepdim=True)*x.shape[-1]**.5


def main():
    assert not (HERE/"completed.json").exists()
    gpu=subprocess.check_output(["nvidia-smi"],text=True)
    free,total=torch.cuda.mem_get_info()
    assert free>19.2*1024**3
    torch.cuda.set_per_process_memory_fraction(19*1024**3/total)
    start=time.monotonic()
    torch.manual_seed(SEED)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    full=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
              attn_implementation="sdpa",local_files_only=True)
    lm=full.language_model.to("cuda").eval()
    del full
    lm.requires_grad_(False)
    embed=lm.get_input_embeddings()
    batches = []
    for number in range(1, 12):
        outdir = HERE / f"batch_{number:02d}"
        outdir.mkdir(exist_ok=True)
        status = outdir / "runtime.json"
        if status.exists() and json.loads(status.read_text()).get("status") == "complete":
            for file, digest in json.loads(status.read_text())["artifact_hashes"].items():
                assert sha(outdir/file) == digest
        else:
            run_batch(outdir, number, lm, embed, tok, gpu)
        batches.append(number)
        print(f"Saved batch {number}/11", flush=True)
    write(HERE/"completed.json",dict(batches=batches,elapsed_seconds=time.monotonic()-start))


def run_batch(outdir, number, lm, embed, tok, gpu):
    start=time.monotonic()
    seed=SEED+number
    torch.manual_seed(seed)
    g=torch.Generator(device="cuda").manual_seed(seed)
    vocab_ids=torch.arange(0,min(100000,len(tok)),97,device="cuda")
    radius=float(embed(vocab_ids).float().norm(dim=-1).median())
    width=embed.weight.shape[-1]
    scale=radius/width**.5
    points=sphere(torch.randn(N,width,device="cuda",generator=g)).requires_grad_(True)
    initial=points.detach().clone()
    walk=initial.clone()
    optim=torch.optim.Adam([points],lr=.06)
    audio_id=tok.convert_tokens_to_ids("<|AUDIO|>")
    templates={}
    def make(prompt,content=None):
        key=(prompt,content)
        if key not in templates:
            prefix="<|audio_bos|><|AUDIO|><|audio_eos|>" if content is None else "The source is a "+content+"."
            s="<|im_start|>user\n"+prefix+"\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n"
            ids=tok(s,return_tensors="pt",add_special_tokens=False).input_ids.to("cuda")
            pos=None if content is not None else int(torch.where(ids[0]==audio_id)[0].item())
            templates[key]=(ids,embed(ids).detach(),pos)
        return templates[key]
    def inputs(p,prompt,content=None):
        ids,base,pos=make(prompt,content)
        b=len(p)
        if pos is None:
            return ids.expand(b,-1),base.expand(b,-1,-1)
        e=torch.cat([base[:,:pos].expand(b,-1,-1),p[:,None,:].to(base.dtype),
                     base[:,pos+1:].expand(b,-1,-1)],dim=1)
        return ids.expand(b,-1),e
    def logits(p,prompt):
        _,e=inputs(p,prompt)
        return lm(inputs_embeds=e,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    def entropy(p):
        return -(p*p.clamp_min(1e-30).log()).sum(-1)
    meta=dict(model=str(MODEL),seed=seed,gpu=gpu,device=os.environ["CUDA_VISIBLE_DEVICES"],host=socket.gethostname(),
              torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),
              radius=radius,steps=32,lr=.06,train_prompts=TRAIN,test_prompts=TEST,property_prompt=PROPERTY,
              hashes={str(p):sha(p) for p in (HERE/"run.py",HERE/"protocol.md",MODEL/"config.json",MODEL/"tokenizer.json")})
    write(outdir/"runtime.json",meta)
    with (outdir/"trace.jsonl").open("x",buffering=1) as trace:
        for step in range(33):
            # Two-pass differentiation: exact objective gradient, one backbone graph at a time.
            with torch.no_grad():
                raw=torch.stack([logits(points*scale,prompt) for prompt in TRAIN])
            surrogate=raw.detach().requires_grad_(True)
            per_point=surrogate.softmax(-1).mean(0)
            info=entropy(per_point.mean(0))-entropy(per_point).mean()
            assert torch.isfinite(info)
            scores=per_point.detach().argmax(-1).tolist()
            trace.write(json.dumps(dict(step=step,objective=float(info.detach()),
                       top_tokens=[tok.decode([x]) for x in scores]))+"\n")
            if step==32:break
            upstream=torch.autograd.grad(-info,surrogate)[0].detach()
            opt_before=points.detach().clone()
            optim.zero_grad(set_to_none=True)
            for i,prompt in enumerate(TRAIN):
                logits(points*scale,prompt).backward(upstream[i])
            assert torch.isfinite(points.grad).all()
            optim.step()
            with torch.no_grad():
                points.copy_(sphere(points))
                cos=torch.nn.functional.cosine_similarity(opt_before,points).clamp(-1,1)[:,None]
                direction=torch.randn(walk.shape,device=walk.device,generator=g)
                direction=sphere(direction-((direction*walk).sum(1,keepdim=True)/width)*walk)
                walk=sphere(cos*walk+(1-cos.square()).clamp_min(0).sqrt()*direction)
    with torch.no_grad():
        jitter=sphere(points+.05*sphere(torch.randn(points.shape,device="cuda",generator=g)))
        arms={k:v.detach()*scale for k,v in dict(initial=initial,walk=walk,optimized=points,jitter=jitter,
                                                        zero=torch.zeros_like(points[:1])).items()}
        for v in list(arms.values())[:-1]:
            assert torch.allclose(v.norm(dim=-1),torch.full((len(v),),radius,device="cuda"),atol=2e-4)
        np.savez(outdir/"points.npz",**{k:v.cpu().numpy() for k,v in arms.items()})
        arms.update(dog=arms["zero"],bell=arms["zero"])
        with (outdir/"responses.jsonl").open("x",buffering=1) as out:
            for arm,vs in arms.items():
                content=arm if arm in ("dog","bell") else None
                for i,q in enumerate(TRAIN+TEST+[PROPERTY]):
                    ids,e=inputs(vs,q,content)
                    gen=lm.generate(input_ids=ids,inputs_embeds=e,attention_mask=torch.ones_like(ids),
                        do_sample=False,max_new_tokens=24,pad_token_id=tok.pad_token_id,
                        eos_token_id=[tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")],
                        use_cache=True)
                    for index,tokens in enumerate(gen[:,ids.shape[1]:]):
                        out.write(json.dumps(dict(arm=arm,index=index,question=i,
                            reply=tok.decode(tokens,skip_special_tokens=True).strip(),token_ids=tokens.tolist()))+"\n")
    meta.update(status="complete",elapsed_seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                artifact_hashes={p:sha(outdir/p) for p in ["responses.jsonl","points.npz","trace.jsonl"]})
    write(outdir/"runtime.json",meta)


if __name__=="__main__":main()
