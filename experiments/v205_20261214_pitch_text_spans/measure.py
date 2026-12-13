"""Partition the audio-following query positions by literal prompt spans."""
import importlib.util
import json
from pathlib import Path
import platform
import time
import torch

ROOT = Path(__file__).resolve().parent
PRIOR = next(ROOT.parent.glob("v203_*"))
spec = importlib.util.spec_from_file_location("v203_routes_spans_parent", PRIOR/"measure.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
p = r.parent
SPANS = ("connector","question","mapping","instruction")


def positions(case,mapping,tok):
    text = p.v182.prompt(p.v182.TEST["pitch"],mapping)
    t = tok(text,add_special_tokens=False,return_offsets_mapping=True)
    offsets = t.offset_mapping
    original = case["ids"].tolist()
    audio = case["mask"].tolist()
    j = 0
    expanded = []
    for i, x in enumerate(original):
        if i and audio[i] and audio[i-1]:
            assert x == original[i-1]
            expanded.append(offsets[j-1])
            continue
        assert x == t.input_ids[j], (i,x,t.input_ids[j])
        expanded.append(offsets[j])
        j+=1
    assert j == len(t.input_ids)
    q = text.index(p.v182.TEST["pitch"])
    a = text.index("A: ",q)
    end = text.index("Answer with",a)
    boundaries = (-1,q,a,end,len(text)+1)
    terms = {name:[] for name in SPANS}
    last_audio = max(i for i,flag in enumerate(audio) if flag)
    permitted = set(range(last_audio+1,len(original)-1))
    for i in permitted:
        start,stop=expanded[i]
        assert start < stop
        overlaps = [max(0,min(stop,v)-max(start,u)) for u,v in zip(boundaries,boundaries[1:])]
        assert max(overlaps)>0
        terms[SPANS[max(range(4),key=overlaps.__getitem__)]].append(i)
    assert set().union(*map(set,terms.values()))==permitted
    assert sum(map(len,terms.values()))==len(permitted)
    return {name:tuple(sorted(pos)) for name,pos in terms.items()}


class SpanRoutes(r.Routes):
    def run_positions(self,cases,x,target,selected,mode="route"):
        self.mode,self.x,self.target=mode,x,target
        self.seen,self.saved=set(),{}
        mask=cases[0]["mask"]
        assert all(torch.equal(mask,c["mask"]) for c in cases)
        self.audio=mask.nonzero().flatten().cuda()
        self.selected=torch.tensor(sorted(selected),device="cuda",dtype=torch.long)
        logits=self.study.logits([(c["emb"],c["pos"]) for c in cases],full=True)
        assert len(self.seen)==len(self.index)
        return logits[:,self.study.ids].cpu(),logits.argmax(1).cpu(),self.saved


@torch.no_grad()
def main():
    before=p.v182.ensure_gpu_idle()
    audited=json.loads((p.ROOT/"audit.json").read_text())
    runtime=json.loads((PRIOR/"runtime.json").read_text())
    weights={q.name:p.v182.path_sha(q) for q in p.v182.MODEL.glob("*.safetensors")}
    assert weights==runtime["base"]["weights"] and p.v182.REVISION==runtime["base"]["revision"]
    idle=p.v182.ensure_gpu_idle()
    torch.manual_seed(2051214)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    study=p.v182.Study()
    m=SpanRoutes(study)
    assert study.ids==[32,33] and not study.net.training
    tok=study.runner.proc.tokenizer
    clean={(x["source"],x["order"],x["mapping"],x["donor"]):x for x in p.load_jsonl(p.ROOT/"clean.jsonl")}
    dest=ROOT/"results"
    dest.mkdir()
    p.v182.write(ROOT/"runtime.json",dict(resource=idle,before_hash=before,host=platform.node(),
                 seed=2051214,code=p.v182.path_sha(Path(__file__)),plan=p.v182.path_sha(ROOT/"PLAN.md"),base=runtime))
    for b in range(32):
        tick=time.monotonic()
        f=p.ROOT/"inputs"/f"{b:03}.pt"
        assert p.v182.path_sha(f)==audited["test"][b]["input_sha"]
        d=torch.load(f,map_location="cpu",weights_only=True)
        meta,groups=d["metadata"],d["groups"]
        keys=[(z["source"],z["order"],z["mapping"]) for z in meta]
        spans=[positions(c,z["mapping"],tok) for c,z in zip(groups["X"],meta,strict=True)]
        assert all(s==spans[0] for s in spans)
        parts={name:set(a) for name,a in spans[0].items()}
        post=set().union(*parts.values())
        assert len(post)==33
        compare={ (x["source"],x["order"],x["mapping"],x["donor"]):x
                  for x in json.loads((PRIOR/"results"/f"{b:03}.json").read_text())["rows"]
                  if x["arm"]=="after_audio"}
        checks,bank,rows={},{},[]
        with m.installed():
            for c in ("X","Y","C"):
                clean_out=m.run_positions(groups[c],None,None,[],"capture")
                checks[f"clean_{c}"]=p.compare(r.candidate([clean[(*k,c)] for k in keys]),clean_out,0.)
                bank[c]=clean_out[2]
            x=m.run_positions(groups["X"],bank["X"],bank["X"],[])
            checks["empty"]=p.compare(r.candidate([clean[(*k,"X")] for k in keys]),x,0.)
            arms={ "all":post}
            arms.update({f"only_{g}":v for g,v in parts.items()})
            arms.update({f"except_{g}":post-v for g,v in parts.items()})
            for c in ("Y","C"):
                for name,selected in arms.items():
                    out=m.run_positions(groups["X"],bank["X"],bank[c],selected)
                    if name=="all":
                        checks[c+"_all"]=p.compare(r.candidate([compare[(*k,c)] for k in keys]),out,0.)
                    rows+= [dict(row,arm=name) for row in p.result_rows(*out[:2],meta,c,-1,tok.decode)]
        p.v182.write(dest/f"{b:03}.json",dict(rows=rows,checks=checks,
                     indices=spans[0],tokens={j:[tok.decode([int(groups["X"][0]["ids"][i])]) for i in v]
                                             for j,v in spans[0].items()}))
        print("verified block", b,round(time.monotonic()-tick,1),flush=True)


if __name__=="__main__":
    main()
