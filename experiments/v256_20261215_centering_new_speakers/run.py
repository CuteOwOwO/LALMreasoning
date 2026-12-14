"""Native model scores and final prompt states for a fully crossed quartet."""
import argparse
from functools import lru_cache
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
pilot = next(ROOT.parent.glob("v248_*"))
sys.path.insert(0, str(pilot))
from fast_inputs import cache_input

spec = importlib.util.spec_from_file_location("four_way_native",pilot/"measure.py")
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)
four.ROOT = ROOT
rep = next(ROOT.parent.glob("v257_*"))
hidden = next(ROOT.parent.glob("v258_*"))
SEED = 2561215


def orders(speaker):
    order = np.random.default_rng(SEED + int(speaker)).permutation(4).tolist()
    if order in ([0,1,2,3],[3,2,1,0]):
        order[0],order[1] = order[1],order[0]
    return ([0,1,2,3],order)


def prompt(options, heard, mapping, labels, condition, style):
    canonical_mapping = mapping.translate(str.maketrans(labels,"ABCD"))
    stem = four.prompt(options, heard, canonical_mapping, condition, style if style!="alternate" else "paraphrase", "ABCD")
    for letter, replacement in zip("ABCD",labels,strict=True):
        stem = stem.replace(f"reply {letter}.", f"reply <{replacement}>.")
    for replacement in labels:
        stem = stem.replace(f"reply <{replacement}>.", f"reply {replacement}.")
    head, _, _ = stem.rpartition("Answer with A, B, C, or D.\n")
    if style=="alternate":
        head = head.replace(" listed phrase, reply ", " candidate, output ").replace(
            "Which phrase is spoken:", "Identify the phrase stated in the recording from these options:")
    return head + f"Answer with {', '.join(labels[:3])}, or {labels[3]}.\n"


def sets(model):
    if model=="omni":
        return [(ROOT,"ABCD","audio","paraphrase"), (ROOT,"ABCD","audio","alternate"),
                (rep,"WXYZ","audio","paraphrase"), (rep,"1234","audio","paraphrase"),
                (rep,"KQMV","audio","paraphrase"), (rep,"ABCD","text","paraphrase"),
                (rep,"WXYZ","text","paraphrase")]
    return [(ROOT,"ABCD","audio","m_first"), (ROOT,"ABCD","audio","alternate")]


@torch.inference_mode()
def run(model, subset):
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    gpu,weights,net,proc,revision = four.load(model)
    check = cache_input(four)
    tokenizer=proc.tokenizer
    length_check={}
    original_unembedding = net.lm_head
    handle = None
    configurations = sets(model)
    if subset=="core":
        configurations = [cfg for cfg in configurations if cfg[0]==ROOT]
    elif subset=="representations":
        configurations = [cfg for cfg in configurations if cfg[0]!=ROOT]
    for dest,labels,condition,style in configurations:
        path=dest/f"{model}-{style}-{condition}-{labels}"
        path.mkdir()
        token_ids=[tokenizer.encode(c,add_special_tokens=False) for c in labels]
        assert all(len(ids)==1 and tokenizer.decode(ids).strip()==label for ids,label in zip(token_ids,labels,strict=True))
        ids=[item[0] for item in token_ids]
        runtime=dict(gpu=gpu,weights=weights,revision=revision,dtype=str(net.dtype),seed=SEED,
                     manifest=four.base.p.sha(ROOT/"manifest.json"),code=four.base.p.sha(Path(__file__)),
                     design=four.base.p.sha(dest/"PLAN.md"),labels=labels,torch=torch.__version__,
                     transformers=four.base.p.transformers.__version__)
        (path/"runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
        mappings=["".join(p) for p in itertools.permutations(labels)]
        collect = model=="omni" and condition=="audio" and style=="paraphrase" and labels in ("ABCD","WXYZ")
        vectors=[]
        with (path/"scores.jsonl").open("x",buffering=1) as out:
            for group in four.items(0,16):
                speaker=group[0]["speaker"]
                for order_id,ix in enumerate(orders(speaker)):
                    candidates=[group[j]["transcript"] for j in ix]
                    for position,recording in enumerate(ix):
                        row=group[recording]
                        wav=ROOT/"audio"/row["bank"]["0"]["wav"][0]["file"]
                        for begin in range(0,len(mappings),8):
                            rules=mappings[begin:begin+8]
                            queries=[dict(prompt=prompt(candidates,row["transcript"],m,labels,condition,style)) for m in rules]
                            bundle=four.base.make_inputs(proc,"omni",queries,[wav]*len(rules),condition).to("cuda")
                            assert bundle.attention_mask[:,-1].all()
                            if not length_check:
                                full=net(**bundle,use_cache=False).logits[:,-1]
                                handle=original_unembedding.register_forward_pre_hook(lambda _,args:(args[0][:,-1:],))
                                one=net(**bundle,use_cache=False).logits[:,-1]
                                length_check["max_error"]=float((full[:,ids]-one[:,ids]).abs().max())
                                length_check["identical_top"]=bool(torch.equal(full.argmax(1),one.argmax(1)))
                                if length_check["max_error"] or not length_check["identical_top"]:
                                    handle.remove()
                            result=net(**bundle,use_cache=False,output_hidden_states=collect)
                            logits=result.logits[:,-1]
                            for m,q,z,top in zip(rules,queries,logits[:,ids].float().tolist(),logits.argmax(1).tolist(),strict=True):
                                out.write(json.dumps(dict(q,speaker=speaker,clip=row["member"],condition=condition,
                                    reversed=bool(order_id),position=position,mapping=m,correct=m[position],
                                    default=labels[position],logits=z,top=tokenizer.decode([top]).strip()))+"\n")
                            if collect:
                                vectors.append(torch.stack([h[:,-1] for h in result.hidden_states], dim=1).cpu())
                print(path.name,speaker,flush=True)
        (path/"input_audit.json").write_text(json.dumps(dict(check,projection=length_check),indent=2)+"\n")
        if collect:
            torch.save(dict(states=torch.cat(vectors), norm=net.model.norm.weight.detach().cpu().float(),
                            unembedding=net.lm_head.weight[ids].detach().cpu().float(),
                            eps=net.model.norm.variance_epsilon, scores_hash=four.base.p.sha(path/"scores.jsonl")),
                       hidden/f"{labels}.pt")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=("omni","omni7b"))
    parser.add_argument("--subset",choices=("all","core","representations"),default="all")
    args=parser.parse_args()
    run(args.model,args.subset)
