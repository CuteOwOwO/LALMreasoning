"""Predict opposing evidence assignments across two text spans."""
import importlib.util
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import torch

ROOT=Path(__file__).resolve().parent
parent_path=next(ROOT.parent.glob("v233_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("matched_handoff",parent_path)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
shared,p224,support,base=p.shared,p.p,p.support,p.base
routes=p.text.routes
SINGLE=(("Z","Z"),("X","Z"),("Y","Z"),("Z","X"),("Z","Y"))
JOINT=tuple(itertools.product(("X","Y"),repeat=2))


def positions(tokenizer, item, device="cuda"):
    last=int(item["mask"].nonzero()[-1,0])
    tail=item["ids"][last+1:].tolist()
    def decode(tokens):
        return tokenizer.decode(tokens,skip_special_tokens=False)
    full=decode(tail)
    q=full.index("Which phrase is spoken in the recording?")
    a=full.index("A:",q)
    answer=full.index("Answer with A or B.",a)
    offsets=[len(decode(tail[:i])) for i in range(len(tail)+1)]
    assert offsets==sorted(offsets)
    spans={"Q":[],"M":[]}
    for i,(start,end) in enumerate(zip(offsets,offsets[1:])):
        for label,l,r in (("Q",q,a),("M",a,answer)):
            overlap=max(0,min(r,end)-max(l,start))
            if overlap and 2*overlap>=end-start:
                spans[label].append(last+1+i)
                break
    assert "Which phrase" in decode([item["ids"][i].item() for i in spans["Q"]])
    assert "B:" in decode([item["ids"][i].item() for i in spans["M"]])
    return {k:torch.tensor(v,dtype=torch.long,device=device) for k,v in spans.items()}


class Mixed(routes.Routes):
    assignments={}
    def attention(self,module,q,k,v,mask,*args,**kwargs):
        j=self.index.get(module)
        if self.mode!="route" or j not in routes.MID:
            return super().attention(module,q,k,v,mask,*args,**kwargs)
        out,aux=super().attention(module,q,k,v,mask,*args,**kwargs)
        for world,selected in self.assignments.items():
            kk,vv=[routes.transplant(z,self.audio,stored) for z,stored in zip((k,v),self.banks[world][j],strict=True)]
            other,_=self.sdpa(module,q,kk,vv,mask,*args,**kwargs)
            out.index_copy_(1,selected,other.index_select(1,selected))
        return out,aux

    def mix(self,items,banks,spans,a,b):
        self.banks=banks
        assignment={}
        for source,label in ((a,"Q"),(b,"M")):
            if source!="Z":
                assignment.setdefault(source,[]).append(spans[label])
        self.assignments={k:torch.cat(v) for k,v in assignment.items()}
        return self.run(items,"route",banks["Z"],banks["Z"],"none")


def clone_bank(bank,device):
    return {k:{j:tuple(x.to(device) for x in v) for j,v in a.items()} for k,a in bank.items()}


def capture_layer(route,j):
    state={}
    def hook(_,args,out):
        state["h"]=(out[0] if isinstance(out,tuple) else out).detach()
    return state,route.study.reader.layers[j].register_forward_hook(hook)


def read_rows(result,meta,token,a,b):
    return [dict(row,q=a,m=b) for row in shared.v226.row_output(result,meta,token)]


@torch.inference_mode()
def main(model):
    phase,selection=p.phase_one(model)
    gpu,weights,study,net,proc,rev=p.init_model(model)
    folder=ROOT/model
    folder.mkdir()
    routes.MID=set(phase)
    route=Mixed(study)
    token=proc.tokenizer
    material=p224.MATERIAL
    sources=json.loads((material/"manifest.json").read_text())["items"]
    support.write(folder/"runtime.json",dict(revision=rev,weights=weights,gpu=gpu,host=platform.node(),
        phase=phase,selection_sha=p224.sha(selection),code=p224.sha(Path(__file__)),plan=p224.sha(ROOT/"PLAN.md"),
        manifest=p224.sha(material/"manifest.json"),transformers=p224.transformers.__version__))
    prepared=[]
    predicted=[]
    solo_raw=[]
    clean_rows=[]
    norm_rows=[]
    for n,(batch,meta) in enumerate(shared.task_pairs(material,"single")):
        tick=time.monotonic()
        d=sources[(2*n+2)%len(sources)]
        wav=d["bank"]["0"]["wav"][0]
        path=material/"audio"/wav["file"]
        assert p224.sha(path)==wav["sha"]
        neutral=[(r,[path]) for r,_ in batch]
        for original,zipped in zip(p.prepare(model,study,net,proc,batch,meta),p.prepare(model,study,net,proc,neutral,meta),strict=True):
            x,y,sub,_=original
            z,_,zmeta,_=zipped
            assert sub==zmeta
            assert all(torch.equal(u[k],v[k]) for u,v in zip(x,z,strict=True) for k in ("ids","mask","pos","active"))
            assert all(torch.equal(u["emb"][~u["mask"]],v["emb"][~v["mask"]]) for u,v in zip(x,z,strict=True))
            spans=positions(token,z[0])
            for item in z[1:]:
                sp=positions(token,item)
                assert all(torch.equal(sp[k],spans[k]) for k in sp)
            state,handle=capture_layer(route,phase[-1])
            try:
                with route.installed():
                    banks={}
                    native={}
                    for label,items in (("X",x),("Y",y),("Z",z)):
                        clean=route.run(items,"capture")
                        banks[label]=clean[2]
                        clean_rows.extend(dict(r,world=label) for r in shared.v226.row_output(clean,sub,token))
                        native[label]=state["h"].clone()
                    single={}
                    for a,b in SINGLE:
                        out=route.mix(z,banks,spans,a,b)
                        block=read_rows(out,sub,token,a,b)
                        single[a,b]=[r["logits"][0]-r["logits"][1] for r in block]
                        solo_raw.extend(block)
                        if a!="Z" or b!="Z":
                            changed=a if a!="Z" else b
                            ids=spans["Q"] if a!="Z" else spans["M"]
                            point=state["h"].index_select(1,ids).float()
                            anchor=native["Z"].index_select(1,ids).float()
                            natural=native[changed].index_select(1,ids).float()
                            def magnitude(t):
                                return t.square().mean((1,2)).sqrt().cpu().tolist()
                            norm_rows.extend(dict(t,q=a,m=b,patched=v,clean_delta=d)
                                for t,v,d in zip(sub,magnitude(point-anchor),magnitude(natural-anchor),strict=True))
                    for a,b in JOINT:
                        for m,i,j,k in zip(sub,single["Z","Z"],single[a,"Z"],single["Z",b],strict=True):
                            predicted.append(dict(m,q=a,m=b,d0=i,q_only=j,m_only=k,pred=j+k-i,
                                stronger=j if abs(j-i)>=abs(k-i) else k))
                    prepared.append((z,sub,{k:v.cpu() for k,v in spans.items()},clone_bank(banks,"cpu")))
            finally:
                handle.remove()
        print(model,"solo",n,round(time.monotonic()-tick,2),flush=True)
    base.jsonl(folder/"clean.jsonl",clean_rows)
    base.jsonl(folder/"solo.jsonl",solo_raw)
    base.jsonl(folder/"norms.jsonl",norm_rows)
    base.jsonl(folder/"predictions.jsonl",predicted)
    support.write(folder/"seal.json",dict(time=time.time(),pred=p224.sha(folder/"predictions.jsonl"),
                                         solo=p224.sha(folder/"solo.jsonl")))
    out=folder/"joint"
    out.mkdir()
    diagonal=[]
    for j,(z,sub,spans,banks) in enumerate(prepared):
        banks=clone_bank(banks,"cuda")
        spans={k:v.cuda() for k,v in spans.items()}
        rows=[]
        with route.installed():
            for a,b in JOINT:
                actual=route.mix(z,banks,spans,a,b)
                if a==b:
                    native_query=routes.query_indices
                    try:
                        routes.query_indices=lambda mask: dict(native_query(mask), qm=torch.cat(tuple(spans.values())).sort().values)
                        ref=route.run(z,"reference",banks["Z"],banks[a],"qm")
                        diagonal.append(base.compare(ref,actual,0.))
                    finally:
                        routes.query_indices=native_query
                rows+=read_rows(actual,sub,token,a,b)
        base.jsonl(out/f"{j:02}.jsonl",rows)
        print(model,"joint",j,flush=True)
    support.write(folder/"finished.json",dict(time=time.time(),diagonal=diagonal))


if __name__=="__main__":
    main(sys.argv[1])
