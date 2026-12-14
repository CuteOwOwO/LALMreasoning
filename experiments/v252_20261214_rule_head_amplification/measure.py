"""Add measured rule-conditioned changes to fixed heads at the final prompt position."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
pilot = next(ROOT.parent.glob("v248_*"))
sys.path.insert(0,str(pilot))
from fast_inputs import cache_input

spec = importlib.util.spec_from_file_location("four_way_native",pilot/"measure.py")
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)


@torch.inference_mode()
def run(layout):
    torch.backends.cuda.matmul.allow_tf32=False
    gpu,weights,net,proc,revision = four.load("omni")
    check = cache_input(four)
    ranking = next(ROOT.parent.glob("v234_*"))/"omni/selection.json"
    selections = json.loads(ranking.read_text())["variants"]
    arms = {}
    for name in ("top4","random0","random1","random2","random3"):
        _, by_layer = selections[name]
        assert set(by_layer)=={"27"}
        arms[name] = by_layer["27"]
    attn = net.model.layers[27].self_attn
    arms["all"] = list(range(attn.num_heads))
    tokenizer = proc.tokenizer
    label_ids = [tokenizer.encode(letter,add_special_tokens=False)[0] for letter in four.LETTERS]
    unembed = net.lm_head.weight[label_ids]
    options = [four.LETTERS,*four.DERANGEMENTS]
    output = ROOT/("omni-"+layout)
    output.mkdir()
    runtime = dict(gpu=gpu, weights=weights, revision=revision, seed=2321214, dtype=str(net.dtype),
        torch=torch.__version__, transformers=four.base.p.transformers.__version__, arms=arms,
        data=four.base.p.sha(pilot/"manifest.json"), ranking=four.base.p.sha(ranking),
        layout=layout,design=four.base.p.sha(ROOT/"PLAN.md"), code=four.base.p.sha(Path(__file__)))
    (output/"runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")

    lens_errors = []

    def forward(bundle, delta=None, heads=None, lens=False):
        cache = {}
        def hook(_, args):
            value = args[0]
            view = value[:, -1].reshape(len(value), attn.num_heads, attn.head_dim)
            cache["heads"] = view.clone()
            if delta is None:
                return
            changed = value.clone()
            last = view.clone()
            last[:,heads] = (last[:,heads].float()+delta[:,heads]).to(last.dtype)
            changed[:, -1] = last.flatten(1)
            return (changed,*args[1:])
        handle = attn.o_proj.register_forward_pre_hook(hook)
        try:
            result = net(**bundle,use_cache=False,output_hidden_states=lens)
        finally:
            handle.remove()
        logits = result.logits[:, -1]
        if lens:
            layers = [net.model.norm(h[:, -1]) for h in result.hidden_states[:-1]]
            layers.append(result.hidden_states[-1][:,-1])
            cache["lens"] = torch.nn.functional.linear(torch.stack(layers),unembed).float().tolist()
            exact = logits[:,label_ids].float().cpu()
            error = (torch.tensor(cache["lens"][-1])-exact).abs().max().item()
            assert error <= .125, error
            lens_errors.append(error)
            cache["lens"][-1] = exact.tolist()
        return (logits[:,label_ids].float().tolist(),logits.argmax(-1).tolist(),cache)

    with (output/"scores.jsonl").open("x",buffering=1) as out:
        for quartet in four.items(8,16):
            for reverse in (False,True):
                candidates = [v["transcript"] for v in quartet[::(-1 if reverse else 1)]]
                cases = []
                for index,row in enumerate(quartet):
                    pos = 3-index if reverse else index
                    wav = pilot/"audio"/row["bank"]["0"]["wav"][0]["file"]
                    prompts = [dict(prompt=four.prompt(candidates,row["transcript"],m,"audio",layout,four.LETTERS))
                               for m in options]
                    bundle = four.base.make_inputs(proc,"omni",prompts,[wav]*len(prompts),"audio").to("cuda")
                    assert bundle.attention_mask.all()
                    native = forward(bundle,lens=True)
                    heads = native[2]["heads"].float()
                    cases.append((row,pos,bundle,native,heads-heads[:1]))
                for i,(row,pos,bundle,native,delta) in enumerate(cases):
                    other_delta = cases[(i+1)%len(cases)][4]
                    variants = {"native":native}
                    if i==0:
                        null = forward(bundle,delta*0,arms["top4"])
                        assert null[:2]==native[:2]
                    for arm,heads in arms.items():
                        variants[arm] = forward(bundle,delta,heads)
                    variants["other_audio"] = forward(bundle,other_delta,arms["top4"])
                    for arm,(scores,tops,cache) in variants.items():
                        for j,mapping in enumerate(options):
                            out.write(json.dumps(dict(speaker=row["speaker"],clip=row["member"], condition="audio",
                                reversed=reverse,default=four.LETTERS[pos],mapping=mapping,correct=mapping[pos],
                                arm=arm,logits=scores[j], top=tokenizer.decode([tops[j]]).strip(),
                                lens=[layer[j] for layer in cache["lens"]] if arm=="native" else None))+"\n")
            print(quartet[0]["speaker"],flush=True)
    (output/"input_audit.json").write_text(json.dumps(dict(check, lens_projection_error=max(lens_errors)),indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("layout",choices=("m_first","paraphrase"))
    run(parser.parse_args().layout)
