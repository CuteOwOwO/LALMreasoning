"""Repeat literal query-span selection on the separate v196 source cohort."""
import importlib.util
import json
from pathlib import Path
import platform
import time
import torch

ROOT = Path(__file__).resolve().parent
PAST = next(ROOT.parent.glob("v205_*"))
COHORT = next(ROOT.parent.glob("v196_*"))
spec = importlib.util.spec_from_file_location("v205_span_clamp",PAST/"measure.py")
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
p,r = prev.p,prev.r


def arms(spans,n):
    con,q,m,d = (set(spans[k]) for k in ("connector","question","mapping","instruction"))
    groups=dict(post=con|q|m|d, question=q, mapping=m, question_mapping=q|m,
                question_instruction=q|d, mapping_instruction_connector=m|d|{min(con)},
                answer={n-1})
    assert len(groups["post"])==33
    assert all(len(groups[g])==21 for g in ("question_mapping","question_instruction","mapping_instruction_connector"))
    return groups


@torch.no_grad()
def main():
    before=p.v182.ensure_gpu_idle()
    d=json.loads((COHORT/"sources.json").read_text())
    data=d["rows"]
    assert len(data)==32 and [s["id"] for s in data]==d["ids"]
    cfg=json.loads((COHORT/"runtime.json").read_text())
    weights={k.name:p.v182.path_sha(k) for k in p.v182.MODEL.glob("*.safetensors")}
    assert weights==cfg["model"]["weights"] and p.v182.REVISION==cfg["model"]["revision"]
    idle=p.v182.ensure_gpu_idle()
    torch.manual_seed(2061214)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    study=p.v182.Study()
    model=prev.SpanRoutes(study)
    assert not study.net.training and study.ids==[32,33]
    tok=study.runner.proc.tokenizer
    dest=ROOT/"results"
    dest.mkdir()
    p.v182.write(ROOT/"runtime.json",dict(resource=idle,before_hash=before,host=platform.node(),seed=2061214,
                 code=p.v182.path_sha(Path(__file__)),plan=p.v182.path_sha(ROOT/"PLAN.md"),
                 source=p.v182.path_sha(COHORT/"sources.json"),prior=cfg["model"]))
    for b in range(16):
        start=time.monotonic()
        bundle=p.prepare(study,data[b*2:(b+1)*2])
        meta,groups=bundle["metadata"],bundle["groups"]
        keys=[(m["source"],m["order"],m["mapping"]) for m in meta]
        stored=json.loads((COHORT/"results"/f"{b:03}.json").read_text())["rows"]
        ref={(s["source"],s["order"],s["mapping"],s["arm"]):s for s in stored}
        spans=[prev.positions(x,m["mapping"],tok) for x,m in zip(groups["X"],meta,strict=True)]
        assert all(s==spans[0] for s in spans)
        masks=arms(spans[0],len(groups["X"][0]["ids"]))
        rows,checks,bank=[],{},{}
        with model.installed():
            for c,inputs in groups.items():
                h=model.run_positions(inputs,None,None,[],"capture")
                checks["clean_"+c]=p.compare(r.candidate([ref[(*k,"clean_"+c)] for k in keys]),h,0.)
                bank[c]=h[2]
            x=model.run_positions(groups["X"],bank["X"],bank["X"],[])
            checks["empty"]=p.compare(r.candidate([ref[(*k,"clean_X")] for k in keys]),x,0.)
            for c in ("Y","C"):
                allq=model.run_positions(groups["X"],bank["X"],bank[c],range(len(groups["X"][0]["ids"])))
                checks["full_"+c]=p.compare(r.candidate([ref[(*k,c+"_mid")] for k in keys]),allq,0.)
                for name,mask in masks.items():
                    v=model.run_positions(groups["X"],bank["X"],bank[c],mask)
                    rows.extend(dict(s,arm=name) for s in p.result_rows(*v[:2],meta,c,-1,tok.decode))
        p.v182.write(dest/f"{b:03}.json",dict(rows=rows,checks=checks,indices={g:sorted(x) for g,x in masks.items()}))
        print(b,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()
