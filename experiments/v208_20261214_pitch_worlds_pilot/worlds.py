"""Gather all solo intervention predictions before running mixed-donor forwards."""
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PREV=next(HERE.parent.glob("v205_*"))
spec=importlib.util.spec_from_file_location("v205_worlds_parent",PREV/"measure.py")
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
p,r=prev.p,prev.r
PROJECT=p.v182


def save_json(path, d):
    PROJECT.write(path,d)


def jsonl(path, rows):
    p.jsonl(path,rows)


def read_audio(root,ref):
    path=root/"audio"/ref["file"]
    raw=path.read_bytes()
    assert PROJECT.path_sha(path)==ref["sha"]
    y=PROJECT.samples(raw).astype(np.float32)
    assert y.shape==(56000,)
    return y


def prepare(study,root,sources,levels):
    proc=study.runner.proc
    pool=r.parent.ExtractorCache(proc.feature_extractor)
    proc.feature_extractor=pool
    study.runner.proc=tap=p.ProcessorTap(proc)
    groups={level:[] for level in levels}
    meta=[]
    try:
        for row in sources:
            pool.entries.clear()
            waves={level:[read_audio(root,x) for x in row["bank"][str(level)]["wav"]] for level in levels}
            for order, mapping in itertools.product(range(2),repeat=2):
                meta.append(dict(source=row["source"],order=order,mapping=mapping))
                for lev,v in waves.items():
                    pair=v if order==0 else v[::-1]
                    emb,pos=study.cache(*pair,PROJECT.TEST["pitch"],mapping)
                    ids=tap.last.input_ids[0].cpu()
                    mask=ids==study.net.config.audio_token_index
                    active=tap.last.attention_mask[0].cpu().bool()
                    assert len(emb)==len(ids)==pos.shape[-1] and active.all()
                    assert int((mask & ~mask.roll(1)).sum())==2
                    groups[lev].append(dict(emb=emb,pos=pos,ids=ids,mask=mask,active=active))
    finally:
        study.runner.proc=proc
        proc.feature_extractor=pool.extractor
    for k,now in groups.items():
        for a,b in zip(groups[0],now,strict=True):
            assert all(torch.equal(a[n],b[n]) for n in ("pos","ids","mask","active"))
            assert torch.equal(a["emb"][~a["mask"]],b["emb"][~b["mask"]])
    return groups,meta


class Mixed(prev.SpanRoutes):
    def attention(self,module,q,k,v,mask,*args,**kwargs):
        if self.mode!="mixed" or module not in self.index:
            return super().attention(module,q,k,v,mask,*args,**kwargs)
        level=self.index[module]
        assert level not in self.seen
        self.seen.add(level)
        base_k,base_v=[r.transplant(a,self.audio,b) for a,b in zip((k,v),self.x[level],strict=True)]
        x,_=self.sdpa(module,q,base_k,base_v,mask,*args,**kwargs)
        if level not in r.MID:
            return x,None
        for donor,selection in self.mixed_banks:
            kd,vd=[r.transplant(a,self.audio,b) for a,b in zip((k,v),donor[level],strict=True)]
            alt,_=self.sdpa(module,q,kd,vd,mask,*args,**kwargs)
            x.index_copy_(1,selection,alt.index_select(1,selection))
        return x,None

    def mixed(self,items,banks,spans,a,b):
        self.mixed_banks=[]
        target={a:list(spans["question"])}
        target.setdefault(b,[]).extend(spans["mapping"])
        for level,loc in target.items():
            if level:
                self.mixed_banks.append((banks[level],torch.tensor(sorted(loc),device="cuda",dtype=torch.long)))
        return self.run_positions(items,banks[0],None,[],"mixed")


def prediction_rows(sol,meta,levels):
    predictions=[]
    for a,b in itertools.product(levels,repeat=2):
        if not a or not b:
            continue
        for i,x in enumerate(meta):
            d0,dq,dm=(sol[q,m][i]["d"] for q,m in ((0,0),(a,0),(0,b)))
            predictions.append(dict(x,q=a,m=b,d0=d0,q_only=dq,m_only=dm,pred=dq+dm-d0,
                              stronger=dq if abs(dq-d0)>=abs(dm-d0) else dm))
    return predictions


def outputs(result,meta,q,m,token):
    return [dict(x,q=q,m=m,logits=log,top=top,decoded=token.decode([top]),d=log[0]-log[1])
            for x,log,top in zip(meta,result[0].tolist(),result[1].tolist(),strict=True)]


def cpu(banks):
    return {n:{j:tuple(z.cpu() for z in kv) for j,kv in layers.items()} for n,layers in banks.items()}


def cuda(banks):
    return {n:{j:tuple(z.cuda() for z in kv) for j,kv in layers.items()} for n,layers in banks.items()}


def validate_native(model, groups, banks, native, spans):
    x=groups[0]
    clean= model.mixed(x,banks,spans,0,0)
    p.compare(native[0],clean,0.)
    with_ends={}
    old=r.MID
    try:
        r.MID = frozenset(range(len(model.index)))
        for level,bank in banks.items():
            full=model.run_positions(x,banks[0],bank,range(len(x[0]["ids"])))
            with_ends[level]=p.compare(native[level],full,0.)
    finally:
        r.MID=old
    return with_ends


def native_check(rows,levels,size):
    report={}
    for lev in (min(levels),max(levels)):
        subset=[v for v in rows if v["level"]==lev]
        assert len(subset)==size*4
        diff=np.array([z["d"]*(-1)**(z["order"]+z["mapping"]) for z in subset]).reshape(-1,4).mean(1)
        report[lev]=int(np.sum(diff*lev>0))
    return report


@torch.no_grad()
def main(root, mode):
    assert mode in ("pilot","heldout")
    before=PROJECT.ensure_gpu_idle()
    date_seed=(208 if mode=="pilot" else 209)*10000+1214
    previous=json.loads((prev.ROOT/"runtime.json").read_text())["base"]["base"]
    weight={q.name:PROJECT.path_sha(q) for q in PROJECT.MODEL.glob("*.safetensors")}
    assert weight==previous["weights"] and PROJECT.REVISION==previous["revision"]
    idle=PROJECT.ensure_gpu_idle()
    torch.manual_seed(date_seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    study=PROJECT.Study()
    model=Mixed(study)
    assert study.ids==[32,33] and not study.net.training
    manifest=json.loads((root/"manifest.json").read_text())
    levels=manifest["nominal_cent_differences"]
    sources=manifest["items"]
    assert len(sources)==(12 if mode=="pilot" else 32)
    if mode=="heldout":
        pilot=json.loads((HERE/"manifest.json").read_text())["items"]
        assert not {r["speaker"] for r in sources}&{v["speaker"] for v in pilot}
    token=study.runner.proc.tokenizer
    save_json(root/"runtime.json",dict(resource=idle,gpu_before_hash=before,host=platform.node(),
        seed=date_seed,base=previous,manifest_sha=PROJECT.path_sha(root/"manifest.json"),
        code_sha=PROJECT.path_sha(Path(__file__)),plan_sha=PROJECT.path_sha(root/"PLAN.md")))
    ready=[]
    predicted=[]
    solo=[]
    clean=[]
    audits=[]
    for start in range(0,len(sources),2):
        tick=time.monotonic()
        groups,meta=prepare(study,root,sources[start:start+2],levels)
        spans=[prev.positions(z,h["mapping"],token) for z,h in zip(groups[0],meta,strict=True)]
        assert all(z==spans[0] for z in spans)
        with model.installed():
            native={lev:model.run_positions(cases,None,None,[],"capture") for lev,cases in groups.items()}
            banks={lev:z[2] for lev,z in native.items()}
            audits.append(validate_native(model,groups,banks,native,spans[0]))
            for lev,sc in native.items():
                clean.extend(dict(z,level=lev) for z in outputs(sc,meta,0,0,token))
            sol={}
            for a,b in [(0,0),*((l,0) for l in levels if l),*((0,l) for l in levels if l)]:
                h=model.mixed(groups[0],banks,spans[0],a,b)
                sol[a,b]=outputs(h,meta,a,b,token)
                solo.extend(sol[a,b])
            predicted.extend(prediction_rows(sol,meta,levels))
            ready.append((groups[0],meta,spans[0],cpu(banks)))
        print("solo",start//2,round(time.monotonic()-tick,1),flush=True)
    jsonl(root/"clean.jsonl",clean)
    jsonl(root/"solo.jsonl",solo)
    jsonl(root/"predictions.jsonl",predicted)
    check=native_check(clean,levels,len(sources))
    save_json(root/"seal.json",dict(predictions_sha=PROJECT.path_sha(root/"predictions.jsonl"),
          solo_sha=PROJECT.path_sha(root/"solo.jsonl"),clean_sha=PROJECT.path_sha(root/"clean.jsonl"),
          expected_hw=check,endpoint_errors=audits,timestamp_utc=time.time()))
    print("SEALED",check,flush=True)
    if min(check.values())<(8 if mode=="pilot" else 22):
        print("clean baseline gate failed",flush=True)
        return
    dest=root/"joint"
    dest.mkdir()
    for index,(x,meta,spans,hostbanks) in enumerate(ready):
        tick=time.monotonic()
        banks=cuda(hostbanks)
        rows=[]
        errors={}
        with model.installed():
            for a,b in itertools.product(levels,repeat=2):
                if not a or not b:
                    continue
                h=model.mixed(x,banks,spans,a,b)
                rows.extend(outputs(h,meta,a,b,token))
                if a==b:
                    alt=model.run_positions(x,banks[0],banks[a],set(spans["question"])|set(spans["mapping"]))
                    errors[a]=p.compare(h,alt,0.)
        jsonl(dest/f"{index:03}.jsonl",rows)
        audits.append(errors)
        print("joint",index,round(time.monotonic()-tick,1),flush=True)
    save_json(root/"joint_audit.json",dict(diagonal=audits[len(ready):],finished_utc=time.time()))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2])
