"""Score complete four-choice permutations at the native answer position."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import platform

import torch
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

ROOT = Path(__file__).resolve().parent
REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
RAW = Path("/mnt/local/i_Angus/lalm_reasoning/omni7b_ae9e1690")
THINKER = RAW.with_name(RAW.name + "_thinker")
spec = importlib.util.spec_from_file_location("binary_inputs", next(ROOT.parent.glob("v238_*")) / "measure.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
LETTERS = "ABCD"
ORDINALS = ("first", "second", "third", "fourth")
PERMUTATIONS = ["".join(p) for p in itertools.permutations(LETTERS)]
DERANGEMENTS = [p for p in PERMUTATIONS if all(a != b for a,b in zip(p,LETTERS))]


def load(model):
    if model != "omni7b":
        gpu, weights, _, net, proc, revision = base.parent.init_model(model)
        return gpu, weights, net, proc, revision
    gpu = base.p.gpu_preflight()
    assert json.loads((THINKER / "source.json").read_text())["revision"] == REVISION
    weights = {f.name: base.p.sha(f) for f in sorted(THINKER.glob("*.safetensors"))}
    base.p.gpu_preflight()
    proc = Qwen2_5OmniProcessor.from_pretrained(RAW, local_files_only=True)
    proc.tokenizer.padding_side = "left"
    net, diagnostics = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        THINKER, dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True, local_files_only=True)
    assert not any(diagnostics.values()), diagnostics
    return gpu, weights, net.to("cuda").eval(), proc, REVISION


def prompt(options, heard, mapping, condition, layout, clause_order):
    question = 'Which phrase is spoken: ' + ", ".join(f'"{option}"' for option in options[:-1]) + f', or "{options[-1]}"?\n'
    if layout == "default":
        rule = "Match each phrase to its listed position. Use the corresponding letter.\n"
    elif layout == "paraphrase":
        rule = " ".join(f"For the {ORDINALS[mapping.index(label)]} listed phrase, reply {label}." for label in clause_order) + "\n"
    else:
        rule = " ".join(f"{label}: {ORDINALS[mapping.index(label)]} listed phrase." for label in clause_order) + "\n"
    body = question + rule if layout in {"q_first","default"} else rule + question
    prefix = f'The recording says "{heard}".\n' if condition == "text" else ""
    return prefix + body + "Answer with A, B, C, or D.\n"


def items(lo,hi):
    data = json.loads((ROOT / "manifest.json").read_text())["items"]
    for index in range(lo,hi):
        group = data[4*index:4*index+4]
        assert len({v["speaker"] for v in group}) == 1 and len({v["transcript"] for v in group}) == 4
        for recording in group:
            wav = recording["bank"]["0"]["wav"][0]
            assert base.p.sha(ROOT / "audio" / wav["file"]) == wav["sha"]
        yield group


@torch.inference_mode()
def run(args):
    torch.manual_seed(2481214)
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu, weights, net, proc, revision = load(args.model)
    torch.manual_seed(2481214)
    model = "omni" if args.model == "omni7b" else args.model
    ids = [proc.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(i)==1 and proc.tokenizer.decode(i).strip()==c for c,i in zip(LETTERS,ids))
    ids = [i[0] for i in ids]
    args.output.mkdir()
    runtime = dict(host=platform.node(),gpu=gpu,weights=weights,revision=revision,torch=torch.__version__,
        transformers=base.p.transformers.__version__,seed=2481214,manifest=base.p.sha(ROOT/"manifest.json"),
        design=base.p.sha(args.plan), code=base.p.sha(Path(__file__)), dtype=str(net.dtype),
        arguments={key:str(value) for key,value in vars(args).items()}, labels=dict(zip(LETTERS,ids)))
    (args.output/"runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
    mappings = (["ABCD"] if args.layout=="default" else
                ["ABCD",*DERANGEMENTS] if args.compact else PERMUTATIONS)
    with (args.output/"scores.jsonl").open("x", buffering=1) as out:
        for group in items(args.lo,args.hi):
            for condition, reversed_list, recording in itertools.product(args.conditions,(False,True),range(4)):
                source = group[recording]
                opts = [v["transcript"] for v in group[::(-1 if reversed_list else 1)]]
                position = 3-recording if reversed_list else recording
                wav = ROOT / "audio" / source["bank"]["0"]["wav"][0]["file"]
                for offset in range(0,len(mappings),args.batch):
                    rules = mappings[offset:offset+args.batch]
                    rows = [dict(speaker=source["speaker"],clip=source["member"],condition=condition,
                                 layout=args.layout,reversed=reversed_list,position=position,mapping=mapping,
                                 correct=mapping[position], default=LETTERS[position],
                                 prompt=prompt(opts,source["transcript"],mapping,condition,args.layout,args.clauses))
                            for mapping in rules]
                    def score(subset):
                        bundle = base.make_inputs(proc,model,subset,[wav]*len(subset),condition)
                        mask = bundle.get("attention_mask")
                        if len(subset)>1 and mask is not None and not bool(mask.all()):
                            for row in subset:
                                score([row])
                            return
                        if model == "omni" and condition == "audio":
                            audio = bundle.input_ids.eq(net.config.audio_token_index)
                            assert ((audio & ~audio.roll(1,1)).sum(1)==1).all()
                        logits = net(**bundle.to("cuda"),use_cache=False).logits[:,-1].float()
                        for row, values, top in zip(subset,logits[:,ids].tolist(),logits.argmax(1).tolist(),strict=True):
                            out.write(json.dumps(dict(row,logits=values,top_id=top,
                                top=proc.tokenizer.decode([top]).strip()))+"\n")
                    score(rows)
            print(args.model, group[0]["speaker"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",choices=("omni","omni7b","voxtral","qwen2_audio","audio_flamingo3"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--plan",type=Path,default=ROOT/"PLAN.md")
    parser.add_argument("--lo",type=int,default=0)
    parser.add_argument("--hi",type=int,default=8)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--conditions",nargs="+",choices=("audio","text"),default=("audio","text"))
    parser.add_argument("--layout",choices=("m_first","q_first","paraphrase","default"),default="m_first")
    parser.add_argument("--clauses",default=LETTERS,choices=(LETTERS,LETTERS[::-1]))
    parser.add_argument("--compact",action="store_true")
    config = parser.parse_args()
    if config.model == "audio_flamingo3":
        config.batch = 1
    run(config)
