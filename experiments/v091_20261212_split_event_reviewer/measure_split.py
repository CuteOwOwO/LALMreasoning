"""Run the predeclared experiments, writing only complete and auditable blocks."""
import argparse
import json
import re
import socket
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V86 = next(ROOT.glob("v086_*"))
V84 = next(ROOT.glob("v084_*"))
sys.path.insert(0, str(V84))
import run
from cached_worker import ExtractorCache

SEED = 861212


def submit(model, j):
    waves = []
    for item in j["waves"]:
        wave = run.waveform(item["path"], item["sha"])
        waves.append(np.zeros_like(wave) if item["mode"] == "silence" else wave)
    result = run.score(model, j["prefix"], waves, j["question"], j["labels"], j["gold"])
    if j.get("setting") in ("none","before","between","after"):
        prefix = j["prefix"]
        start = prefix.index("Target:")
        locations = [m.end() for m in re.finditer(r"Reviewer: \w+", prefix)]
        assert len(locations)==2
        result["rule_target_distances"] = [len(model.ids(prefix[loc:start])) for loc in locations]
    return {k:result[k] for k in result if k not in ("question","labels","gold")}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("shard",type=int,choices=(0,1))
    args=parser.parse_args()
    resource=run.ensure_gpu_idle()
    run.torch.manual_seed(SEED)
    np.random.seed(SEED)
    model=run.Runner()
    cache=ExtractorCache(model.proc.feature_extractor)
    model.proc.feature_extractor=cache
    common_files=[V86/"prepare.py",Path(__file__),V84/"run.py",V84/"cached_worker.py",
                  *sorted(run.MODEL.glob("*.safetensors"))]
    common_hashes={str(p):run.sha(p) for p in common_files}
    for version in range(91,94):
        directory=next(ROOT.glob(f"v{version:03d}_*"))
        manifest=directory/"jobs.json"
        data=json.loads(manifest.read_text())
        assert data["seed"]==SEED and data["version"]==version
        runtime=dict(host=socket.gethostname(),seed=SEED,resource=resource,shard=args.shard,
                     dtype=str(next(model.net.parameters()).dtype),revision=run.REVISION,
                     torch=run.torch.__version__,transformers=run.transformers.__version__,
                     hashes={**common_hashes, **{p.name:run.sha(p) for p in directory.glob("prepare_*.py")}, "jobs.json":run.sha(manifest),"DESIGN.md":run.sha(directory/"DESIGN.md")})
        report=directory/f"runtime_{args.shard}.json"
        if report.exists():
            assert json.loads(report.read_text())["hashes"]==runtime["hashes"]
        else:
            run.write(report,runtime)
        for block in data["blocks"]:
            b=block["id"]
            if b%2!=args.shard:
                continue
            path=directory/f"block_{b:03d}.json"
            if path.exists():
                assert len(json.loads(path.read_text())["predictions"])==len(block["jobs"])
                continue
            cache.entries.clear()
            out=[]
            # Keep stable references to the derived silence for cache identity.
            silence={}
            for job in block["jobs"]:
                if job["waves"] and job["waves"][0]["mode"]=="silence":
                    source=job["waves"][0]
                    key=source["path"],source["sha"]
                    if key not in silence:
                        silence[key]=np.zeros_like(run.waveform(*key))
                    pred=run.score(model,job["prefix"],[silence[key]],job["question"],job["labels"],None)
                    out.append({k:v for k,v in pred.items() if k not in ("question","labels","gold")})
                else:
                    out.append(submit(model,job))
            assert not path.exists()
            run.write(path,dict(id=b,manifest_hash=runtime["hashes"]["jobs.json"],predictions=out))
            print(version,b,len(out),flush=True)
    print("all assigned blocks completed",flush=True)

if __name__=="__main__":
    main()
