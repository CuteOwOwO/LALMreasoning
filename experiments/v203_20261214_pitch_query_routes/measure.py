"""Route clean donor audio K/V to selected query positions under native SDPA."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import torch
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as omni

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v188_*"))
WINDOW = next(ROOT.parent.glob("v194_*"))
spec = importlib.util.spec_from_file_location("v188_pitch_kv_routes_parent", PARENT/"measure.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
MID = frozenset(range(19,24))
ARMS = ("all", "answer", "other_text", "after_audio", "before_or_between_audio", "audio_only")


def query_indices(mask):
    n = len(mask)
    assert not mask[-1]
    positions = torch.arange(n)
    last_audio = int(mask.nonzero()[-1])
    before = positions <= last_audio
    ans = positions == n-1
    choices = dict(all=positions >= 0, answer=ans, other_text=(~mask & ~ans),
                   after_audio=(~mask & ~ans & ~before), before_or_between_audio=(~mask & ~ans & before),
                   audio_only=mask, none=positions < 0)
    assert torch.equal(choices["after_audio"] | choices["before_or_between_audio"], choices["other_text"])
    assert not torch.any(choices["after_audio"] & choices["before_or_between_audio"])
    assert sum(int(choices[k].sum()) for k in ("answer","other_text","audio_only")) == n
    return {name: choice.nonzero().flatten().cuda() for name,choice in choices.items()}


def transplant(origin, idx, new):
    assert (origin.shape[0],origin.shape[1],len(idx),origin.shape[-1]) == tuple(new.shape)
    clone = origin.clone()
    clone.index_copy_(2,idx,new)
    return clone


def candidate(rows):
    return (torch.tensor([r["logits"] for r in rows]),torch.tensor([r["top"] for r in rows]))


class Routes:
    def __init__(self, study):
        self.study = study
        self.index = {layer.self_attn:i for i,layer in enumerate(study.reader.layers)}
        self.interface = omni.ALL_ATTENTION_FUNCTIONS
        self.sdpa = self.interface["sdpa"]

    @contextmanager
    def installed(self):
        assert "sdpa" not in self.interface._local_mapping
        self.interface["sdpa"] = self.attention
        try: yield
        finally:
            del self.interface["sdpa"]
            assert self.interface["sdpa"] is self.sdpa

    def attention(self,module,q,k,v,mask,*args,**kwargs):
        if module not in self.index:
            return self.sdpa(module,q,k,v,mask,*args,**kwargs)
        j = self.index[module]
        assert j not in self.seen
        self.seen.add(j)
        idx = self.audio
        if self.mode == "capture":
            self.saved[j] = (k.index_select(2,idx),v.index_select(2,idx))
            return self.sdpa(module,q,k,v,mask,*args,**kwargs)
        base_k,base_v = [transplant(p,idx,r) for p,r in zip((k,v),self.x[j],strict=True)]
        if j not in MID or not len(self.selected):
            return self.sdpa(module,q,base_k,base_v,mask,*args,**kwargs)
        swap_k,swap_v = [transplant(p,idx,r) for p,r in zip((k,v),self.target[j],strict=True)]
        alt,_ = self.sdpa(module,q,swap_k,swap_v,mask,*args,**kwargs)
        if len(self.selected) == q.shape[-2]:
            return alt,None
        ref,_ = self.sdpa(module,q,base_k,base_v,mask,*args,**kwargs)
        assert ref.shape[1] == q.shape[-2]
        ref.index_copy_(1,self.selected,alt.index_select(1,self.selected))
        return ref,None

    def run(self,cases,mode,x=None,target=None,arm="none"):
        self.mode,self.x,self.target = mode,x,target
        self.seen,self.saved = set(),{}
        mask = cases[0]["mask"]
        assert all(torch.equal(c["mask"],mask) and c["active"].all() for c in cases)
        self.audio = mask.nonzero().flatten().cuda()
        queries = query_indices(mask)
        self.selected = queries[arm]
        logits = self.study.logits([(c["emb"],c["pos"]) for c in cases],full=True)
        assert len(self.seen) == len(self.index)
        return (logits[:,self.study.ids].cpu(),logits.argmax(1).cpu(),self.saved,
                {a:len(v) for a,v in queries.items()})


@torch.no_grad()
def main():
    start_gpu = parent.v182.ensure_gpu_idle()
    rt = json.loads((PARENT/"runtime_recover.json").read_text())
    audit = json.loads((PARENT/"audit.json").read_text())
    weights = {p.name: parent.v182.path_sha(p) for p in parent.v182.MODEL.glob("*.safetensors")}
    assert weights == rt["weights"] and parent.v182.REVISION == rt["revision"]
    idle = parent.v182.ensure_gpu_idle()
    torch.manual_seed(2031214)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = parent.v182.Study()
    route = Routes(study)
    L = len(route.index)
    assert study.ids == rt["answer_ids"] and L == rt["layers"] and not study.net.training
    clean = {(r["source"],r["order"],r["mapping"],r["donor"]):r for r in parent.load_jsonl(PARENT/"clean.jsonl")}
    donor_ref = {}
    for path in sorted((WINDOW/"results_0").glob("*.jsonl")):
        for r in parent.load_jsonl(path):
            if r["arm"] in ("Y_mid","C_mid"):
                donor_ref[r["source"],r["order"],r["mapping"],r["donor"]] = r
    assert len(donor_ref) == 512
    out = ROOT/"results"
    out.mkdir()
    parent.v182.write(ROOT/"runtime.json",dict(resource=idle, before_hash=start_gpu, host=platform.node(),
                      seed=2031214, base=rt, script=parent.v182.path_sha(Path(__file__)),
                      plan=parent.v182.path_sha(ROOT/"PLAN.md"),
                      reference=parent.v182.path_sha(WINDOW/"summary.json")))
    for b in range(32):
        tick = time.monotonic()
        file = PARENT/"inputs"/f"{b:03}.pt"
        assert parent.v182.path_sha(file) == audit["test"][b]["input_sha"]
        data = torch.load(file, map_location="cpu", weights_only=True)
        groups,meta = data["groups"],data["metadata"]
        keys = [(m["source"],m["order"],m["mapping"]) for m in meta]
        rows,checks,bank = [],{},{}
        with route.installed():
            for c,items in groups.items():
                actual = route.run(items,"capture")
                expected = candidate([clean[(*key,c)] for key in keys])
                checks[f"clean_{c}"] = parent.compare(expected,actual,0.)
                bank[c] = actual[2]
            x = candidate([clean[(*key,"X")] for key in keys])
            checks["clamp_X"] = parent.compare(x,route.run(groups["X"],"route",bank["X"],bank["X"]),0.)
            for c in ("Y","C"):
                for arm in ARMS:
                    r = route.run(groups["X"],"route",bank["X"],bank[c],arm)
                    if arm == "all":
                        checks[f"{c}_all"] = parent.compare(candidate([donor_ref[(*key,c)] for key in keys]),r,0.)
                    if arm == "audio_only":
                        checks[f"{c}_audio_only"] = parent.compare(x,r,0.)
                    for row in parent.result_rows(*r[:2],meta,c,-1,study.runner.proc.tokenizer.decode):
                        row.pop("k")
                        rows.append(dict(row,arm=arm))
        parent.v182.write(out/f"{b:03}.json",dict(rows=rows,checks=checks,query_sizes=r[3]))
        print("checked block",b,round(time.monotonic()-tick,1),flush=True)


if __name__ == "__main__":
    main()
