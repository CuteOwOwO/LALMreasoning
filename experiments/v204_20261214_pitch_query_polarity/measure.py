"""Test the same pitch bank against opposite audio questions."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import torch

ROOT = Path(__file__).resolve().parent
OLD = next(ROOT.parent.glob("v196_*"))
WINDOW = next(ROOT.parent.glob("v194_*"))
spec = importlib.util.spec_from_file_location("v194_polarity_window", WINDOW/"measure.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
p = w.parent
MID = tuple(range(19,24))
HIGH = p.v182.TEST["pitch"]
LOW = HIGH.replace("higher", "lower")
assert HIGH != LOW


def choose():
    d = json.loads((OLD/"sources.json").read_text())
    previous = set(d["ids"]+d["excluded"])
    data = json.loads((p.PARENT/"manifest.json").read_text())["data"]
    used = []
    for word in ("down","up"):
        available = sorted((r for r in data if r["split"]=="train" and r["id"] not in previous and r["word"]==word),
                           key=lambda s:s["id"])
        assert len(available) >= 12
        used.extend(available[:12])
    other = {r["speaker"] for r in data if r["split"]=="test" or r["id"] in previous}
    assert len({r["speaker"] for r in used})==24 and not any(r["speaker"] in other for r in used)
    return used


def prepare(study, rows):
    h = p.prepare(study,rows)
    try:
        p.v182.TEST["pitch"] = LOW
        l = p.prepare(study,rows)
    finally:
        p.v182.TEST["pitch"] = HIGH
    assert h["metadata"] == l["metadata"]
    for c in h["groups"]:
        for x,y in zip(h["groups"][c],l["groups"][c],strict=True):
            assert torch.equal(x["mask"],y["mask"]) and torch.equal(x["pos"],y["pos"])
            end = int(x["mask"].nonzero()[-1])
            assert torch.equal(x["ids"][:end+1],y["ids"][:end+1])
            assert torch.equal(x["emb"][:end+1],y["emb"][:end+1])
            assert int((x["ids"] != y["ids"]).sum())==1
    return h,l


@torch.no_grad()
def main():
    before = p.v182.ensure_gpu_idle()
    data = choose()
    previous = json.loads((OLD/"runtime.json").read_text())
    weights = {f.name:p.v182.path_sha(f) for f in p.v182.MODEL.glob("*.safetensors")}
    assert p.v182.REVISION == previous["model"]["revision"] and weights == previous["model"]["weights"]
    idle = p.v182.ensure_gpu_idle()
    torch.manual_seed(2041214)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    study = p.v182.Study()
    assert study.ids == [32,33] and not study.net.training
    replay = w.WindowReplay(study)
    L = len(replay.layers)
    dest = ROOT/"results"
    dest.mkdir()
    p.v182.write(ROOT/"runtime.json",dict(resource=idle,before_hash=before,host=platform.node(),
                 base=previous["model"],seed=2041214,window=MID,prompts=[HIGH,LOW],
                 scripts={n:p.v182.path_sha(ROOT/n) for n in ("measure.py","PLAN.md")}))
    p.v182.write(ROOT/"sources.json",dict(ids=[r["id"] for r in data],rows=data))
    for b in range(0,len(data),2):
        now = time.monotonic()
        h,l = prepare(study,data[b:b+2])
        rows,errors,bank = [],{},{}
        with replay.armed():
            for name, d in (("higher",h),("lower",l)):
                groups,meta = d["groups"], d["metadata"]
                for c,items in groups.items():
                    clean = replay.forward(items,"capture")
                    if name=="higher":
                        bank[c] = clean[2]
                    else:
                        assert bank[c].keys()==clean[2].keys()
                        assert all(torch.equal(bank[c][k],clean[2][k]) for k in bank[c])
                    native = replay.forward(items)
                    tol = float((clean[0]-native[0]).abs().max())
                    assert torch.equal(clean[1],native[1])
                    end = replay.window(groups["X"],bank["X"],bank[c],range(L),(0,1))
                    errors[name+"_"+c] = p.compare(clean,end,tol)
                    rows.extend(dict(s,question=name,arm="clean_"+c) for s in
                                p.result_rows(*clean[:2],meta,c,L,study.runner.proc.tokenizer.decode))
                for c in ("Y","C"):
                    switched=replay.window(groups["X"],bank["X"],bank[c],MID,(0,1))
                    rows.extend(dict(s,question=name,arm=c+"_mid") for s in
                                p.result_rows(*switched[:2],meta,c,MID[0],study.runner.proc.tokenizer.decode))
        p.v182.write(dest/f"{b//2:03}.json",dict(rows=rows,endpoint_errors=errors))
        print("verified block",b//2,round(time.monotonic()-now,1),flush=True)


if __name__=="__main__":
    main()
