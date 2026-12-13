"""Swap equally long option-mapping and answer-instruction text blocks."""
import importlib.util
import json
from pathlib import Path
import platform
import time
import torch

ROOT=Path(__file__).resolve().parent
PAST=next(ROOT.parent.glob("v205_*"))
COHORT=next(ROOT.parent.glob("v204_*"))
spec=importlib.util.spec_from_file_location("v205_span_order_parent",PAST/"measure.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
p,r=prior.p,prior.r
Q=p.v182.TEST["pitch"]+"\n"
I="Give your answer using only one capital English letter.\n"
original=p.v182.prompt
LAYOUTS=("mapping_first","instruction_first")


def render(mapping,layout):
    # Replace the text after the native audio placeholders, retaining their tokens.
    old=original(p.v182.TEST["pitch"],mapping)
    head=old[:old.index(Q)]
    choices=("first","second")[::(-1 if mapping else 1)]
    M=f"A: {choices[0]} recording. B: {choices[1]} recording.\n"
    order=(("mapping",M),("instruction",I))
    if layout=="instruction_first":
        order=order[::-1]
    segments=(("question",Q),*order)
    start=len(head)
    bounds={}
    for role,block in segments:
        bounds[role]=(start,start+len(block))
        start+=len(block)
    return head+"".join(line for _,line in segments)+p.v182.SUFFIX,bounds


def prepare(study,data,layout):
    def revised(question,mapping):
        assert question+"\n"==Q
        return render(mapping,layout)[0]
    try:
        p.v182.prompt=revised
        return p.prepare(study,data)
    finally:
        p.v182.prompt=original


def masks(case,mapping,layout,tok):
    text,bounds=render(mapping,layout)
    t=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    expanded=[]
    j=0
    aud=case["mask"].tolist()
    ids=case["ids"].tolist()
    for i,x in enumerate(ids):
        if i and aud[i] and aud[i-1]:
            expanded.append(t.offset_mapping[j-1])
            continue
        assert x==t.input_ids[j]
        expanded.append(t.offset_mapping[j])
        j+=1
    assert j==len(t.input_ids)
    parts={k:set() for k in bounds}
    for i,(a,b) in enumerate(expanded):
        for k,(u,v) in bounds.items():
            if max(a,u)<min(b,v):
                assert a>=u and b<=v, (a,b,u,v)
                parts[k].add(i)
    q,m,ins=(parts[k] for k in ("question","mapping","instruction"))
    assert (len(q),len(m),len(ins))==(11,10,10) and len(q|m|ins)==31
    all_q=set(range(len(ids)))
    last_audio=max(i for i,x in enumerate(aud) if x)
    return dict(all_query=all_q,post=set(range(last_audio+1,len(ids)-1)),qm=q|m,qi=q|ins)


def setup(study,bundle,layout):
    meta=bundle["metadata"]
    groups=bundle["groups"]
    tok=study.runner.proc.tokenizer
    pos=[masks(a,h["mapping"],layout,tok) for a,h in zip(groups["X"],meta,strict=True)]
    assert all(z==pos[0] for z in pos)
    return pos[0]


@torch.no_grad()
def main():
    first=p.v182.ensure_gpu_idle()
    data=json.loads((COHORT/"sources.json").read_text())["rows"]
    base=json.loads((COHORT/"runtime.json").read_text())
    assert len(data)==24 and len({r["speaker"] for r in data})==24
    weights={f.name:p.v182.path_sha(f) for f in p.v182.MODEL.glob("*.safetensors")}
    assert weights==base["base"]["weights"] and p.v182.REVISION==base["base"]["revision"]
    idle=p.v182.ensure_gpu_idle()
    torch.manual_seed(2071214)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    study=p.v182.Study()
    assert study.ids==[32,33] and not study.net.training
    tok=study.runner.proc.tokenizer
    model=prior.SpanRoutes(study)
    window=importlib.util.spec_from_file_location("v194_order_window_reference",
             next(ROOT.parent.glob("v194_*/measure.py")))
    reference_module=importlib.util.module_from_spec(window)
    window.loader.exec_module(reference_module)
    reference=reference_module.WindowReplay(study)
    src_hash=p.v182.path_sha(COHORT/"sources.json")
    out=ROOT/"results"
    out.mkdir()
    p.v182.write(ROOT/"runtime.json",dict(before_hash=first,resource=idle,host=platform.node(),base=base["base"],
                 sources=src_hash,script=p.v182.path_sha(Path(__file__)),plan=p.v182.path_sha(ROOT/"PLAN.md"),seed=2071214))
    for b in range(12):
        tick=time.monotonic()
        layouts={l:prepare(study,data[b*2:(b+1)*2],l) for l in LAYOUTS}
        assert layouts[LAYOUTS[0]]["metadata"]==layouts[LAYOUTS[1]]["metadata"]
        meta=layouts[LAYOUTS[0]]["metadata"]
        selections={l:setup(study,d,l) for l,d in layouts.items()}
        a,b_mask=(selections[l] for l in LAYOUTS)
        assert a["post"]==b_mask["post"] and a["qm"]==b_mask["qi"] and a["qi"]==b_mask["qm"]
        rows,checks=[],{}
        for layout,bundle in layouts.items():
            groups=bundle["groups"]
            select=selections[layout]
            with reference.armed():
                clean0={c:reference.forward(items,"capture") for c,items in groups.items()}
                expected={c:reference.window(groups["X"],clean0["X"][2],clean0[c][2],range(19,24),(0,1))
                          for c in ("Y","C")}
            with model.installed():
                clean1={c:model.run_positions(items,None,None,[],"capture") for c,items in groups.items()}
                for c in ("X","Y","C"):
                    checks[layout+"_clean_"+c]=p.compare(clean0[c],clean1[c],0.)
                    rows.extend(dict(s,layout=layout,arm="clean_"+c) for s in
                                p.result_rows(*clean1[c][:2],meta,c,-1,tok.decode))
                x=clean1["X"][2]
                actual=model.run_positions(groups["X"],x,x,[])
                checks[layout+"_empty"]=p.compare(clean1["X"],actual,0.)
                for c in ("Y","C"):
                    y=clean1[c][2]
                    allq=model.run_positions(groups["X"],x,y,select["all_query"])
                    checks[layout+"_all_"+c]=p.compare(expected[c],allq,0.)
                    for name in ("post","qm","qi"):
                        actual=model.run_positions(groups["X"],x,y,select[name])
                        rows.extend(dict(s,layout=layout,arm=name) for s in
                                    p.result_rows(*actual[:2],meta,c,-1,tok.decode))
        p.v182.write(out/f"{b:03}.json",dict(rows=rows,checks=checks,
                     indices={a:{k:sorted(v) for k,v in g.items()} for a,g in selections.items()}))
        print(b,round(time.monotonic()-tick,1),flush=True)


if __name__=="__main__":
    main()
