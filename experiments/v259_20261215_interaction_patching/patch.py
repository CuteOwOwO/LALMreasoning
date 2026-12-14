"""Inject factorial interaction vectors at a fixed Omni-3B decoder block."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
fresh=next(ROOT.parent.glob("v256_*"))
layers_dir=next(ROOT.parent.glob("v258_*"))
cross_dir=next(ROOT.parent.glob("v260_*"))
rep=next(ROOT.parent.glob("v257_*"))
spec=importlib.util.spec_from_file_location("fresh_runner",fresh/"run.py")
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
four=runner.four
LAYER=27
SEED=2591215


def input_table(labels):
    score_dir=fresh if labels=="ABCD" else rep
    score=score_dir/f"omni-paraphrase-audio-{labels}"/"scores.jsonl"
    raw=torch.load(layers_dir/f"{labels}.pt",map_location="cpu",weights_only=True)
    assert raw["scores_hash"]==four.base.p.sha(score)
    rows=list(map(json.loads,score.read_text().splitlines()))
    speakers=list(dict.fromkeys(r["speaker"] for r in rows))
    states=raw["states"][:,LAYER+1].float().reshape(16,2,4,24,-1)
    perm=list(dict.fromkeys(r["mapping"] for r in rows))
    circular=[perm.index(labels[i:]+labels[:i]) for i in range(4)]
    clips=states[:,:,:,circular].mean(3,keepdim=True)
    rule=states[:6].mean((0,1,2),keepdim=True)
    interaction=states-clips-(rule-rule[:,:,:,circular].mean(3,keepdim=True))
    return rows,speakers,perm,interaction,clips


def normalize(proposal,reference):
    return proposal*(reference.norm(dim=-1,keepdim=True)/proposal.norm(dim=-1,keepdim=True).clamp_min(1e-8))


@torch.inference_mode()
def run(mode):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(SEED)
    gpu,weights,net,proc,revision=four.load("omni")
    check=runner.cache_input(four)
    out=ROOT if mode=="within" else cross_dir
    rows,speakers,rules,delta,audio_bias=input_table("ABCD")
    if mode=="cross":
        _,other_speakers,_,donor,_=input_table("WXYZ")
        assert speakers==other_speakers
    selected=[i for i,m in enumerate(rules) if m not in ("ABCD","BCDA","CDAB","DABC") and all(a!=b for a,b in zip(m,"ABCD",strict=True))]
    assert len(selected)==6
    ids=[proc.tokenizer.encode(c,add_special_tokens=False)[0] for c in "ABCD"]
    last=net.lm_head.register_forward_pre_hook(lambda _,args:(args[0][:,-1:],))
    details=dict(revision=revision,gpu=gpu,weights=weights,seed=SEED,dtype=str(net.dtype),
                 code=four.base.p.sha(Path(__file__)),design=four.base.p.sha(out/"PLAN.md"),
                 manifest=four.base.p.sha(fresh/"manifest.json"),layer=LAYER,
                 source_state_hash={label:four.base.p.sha(layers_dir/f"{label}.pt")
                     for label in (("ABCD",) if mode=="within" else ("ABCD","WXYZ"))},
                 torch=torch.__version__,transformers=four.base.p.transformers.__version__)
    (out/"runtime.json").write_text(json.dumps(details,indent=2)+"\n")
    reference_max=0.
    same_top=total=0
    with (out/"scores.jsonl").open("x",buffering=1) as stream:
        for si,quartet in enumerate(four.items(0,16)):
            if si<6:
                continue
            assert quartet[0]["speaker"]==speakers[si]
            for oi,order in enumerate(runner.orders(speakers[si])):
                for p,which in enumerate(order):
                    recording=quartet[which]
                    wav=fresh/"audio"/recording["bank"]["0"]["wav"][0]["file"]
                    indices=[rules.index("ABCD"),*selected]
                    offset=((si*2+oi)*4+p)*24
                    chosen=[rows[offset+i] for i in indices]
                    assert all(r["clip"]==recording["member"] and r["position"]==p for r in chosen)
                    bundle=four.base.make_inputs(proc,"omni",chosen,[wav]*len(chosen),"audio").to("cuda")
                    assert bundle.attention_mask.all()
                    preferred=delta[si,oi,p,indices]
                    wrong=[next(j for j in selected if rules[j][p]!=rules[i][p]) for i in indices]
                    random=normalize(torch.randn_like(preferred),preferred)
                    if mode=="within":
                        arms=dict(native=None,add=preferred,subtract=-preferred,
                                  wrong_rule=normalize(delta[si,oi,p,wrong],preferred),
                                  different_audio=normalize(delta[si,oi,(p+1)%4,indices],preferred),
                                  audio_mean=normalize(audio_bias[si,oi,p].expand_as(preferred),preferred),random=random)
                    else:
                        arms=dict(native=None,within=preferred,transfer=normalize(donor[si,oi,p,indices],preferred),
                                  wrong_rule=normalize(donor[si,oi,p,wrong],preferred),
                                  different_audio=normalize(donor[si,oi,(p+1)%4,indices],preferred),random=random)
                    if si==6 and oi==p==0:
                        arms["zero"]=preferred*0
                    orig=None
                    for arm,vector in arms.items():
                        def add(_,args,result):
                            hidden_state=result[0]
                            value=hidden_state.clone()
                            value[:,-1]=(hidden_state[:,-1].float()+vector.to(value.device)).to(value.dtype)
                            return (value,*result[1:])
                        handle=net.model.layers[LAYER].register_forward_hook(add) if vector is not None else None
                        try:
                            logits=net(**bundle,use_cache=False).logits[:,-1]
                        finally:
                            if handle:
                                handle.remove()
                        z=logits[:,ids].float().cpu()
                        top=logits.argmax(1).tolist()
                        if arm=="native":
                            orig=z,top
                            reference_max=max(reference_max,float((z-torch.tensor([r["logits"] for r in chosen])).abs().max()))
                            same_top+=sum(proc.tokenizer.decode([t]).strip()==r["top"] for t,r in zip(top,chosen,strict=True))
                            total+=len(chosen)
                        if arm=="zero":
                            assert torch.equal(orig[0],z) and orig[1]==top
                        for j,(row,score,token) in enumerate(zip(chosen,z.tolist(),top,strict=True)):
                            stream.write(json.dumps(dict(row,arm=arm,logits=score,top=proc.tokenizer.decode([token]).strip(),
                                norm=None if vector is None else float(vector[j].norm()),wrong_rule=rules[wrong[j]]))+"\n")
            print(mode,speakers[si],flush=True)
    last.remove()
    (out/"audit.json").write_text(json.dumps(dict(check,zero_valid=True,reference_max=reference_max,
        reference_same_top=same_top,reference_n=total),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("within","cross"))
    run(parser.parse_args().mode)
