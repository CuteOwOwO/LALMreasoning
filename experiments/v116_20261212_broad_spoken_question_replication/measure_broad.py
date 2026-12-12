"""Run one physical card across the campaign, with immutable output blocks."""
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V96=next(ROOT.glob("v096_*"))
V84=next(ROOT.glob("v084_*"))
sys.path.insert(0,str(V84))
import run
from cached_worker import ExtractorCache

SEED=961212

def main(shard,attempt):
    resource=run.ensure_gpu_idle()
    run.torch.manual_seed(SEED)
    np.random.seed(SEED)
    model=run.Runner()
    cache=ExtractorCache(model.proc.feature_extractor)
    model.proc.feature_extractor=cache
    files=[Path(__file__),HERE/"prepare_broad.py",next(ROOT.glob("v117_*"))/"prepare_composition.py",V96/"prepare_campaign.py",V96/"speech_manifest.json",
           next(ROOT.glob("v118_*"))/"prepare_position_questions.py",next(ROOT.glob("v118_*"))/"speech_manifest.json",V84/"run.py",V84/"cached_worker.py",
           *sorted(run.MODEL.glob("*.safetensors"))]
    hashes={str(p):run.sha(p) for p in files}
    # The instruction, recognition and the primary written-rules contrasts run first.
    for v in (116,117,118):
        d=next(ROOT.glob(f"v{v:03}_*"))
        manifest=d/"jobs.json"
        data=json.loads(manifest.read_text())
        digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
        runtime=dict(revision=run.REVISION,resource=resource,host=socket.gethostname(),shard=shard,attempt=attempt,
                     torch=run.torch.__version__,transformers=run.transformers.__version__,
                     dtype=str(next(model.net.parameters()).dtype),seed=SEED,
                     hashes=dict(hashes,**{"jobs.json":digest,"DESIGN.md":run.sha(d/"DESIGN.md")}))
        report=d/f"runtime_{shard}_{attempt}.json"
        assert not report.exists()
        run.write(report,runtime)
        for b in data["blocks"]:
            if b["id"]%2!=shard:
                continue
            path=d/f"block_{b['id']:03d}.json"
            if path.exists():
                old=json.loads(path.read_text())
                assert old["manifest_hash"]==digest and len(old["predictions"])==len(b["jobs"])
                continue
            cache.entries.clear()
            predictions=[]
            # Retain wave arrays for the entire block. ExtractorCache keys by identity.
            refs={}
            for j in b["jobs"]:
                waves=[]
                for ref in j["waves"]:
                    key=ref["path"],ref["sha"],ref["mode"]
                    if key not in refs:
                        x=run.waveform(*key[:2])
                        refs[key]=np.zeros_like(x) if key[2]=="silence" else x
                    waves.append(refs[key])
                s=run.score(model,j["prefix"],waves,j["question"],j["labels"],j["gold"])
                predictions.append({k:val for k,val in s.items() if k not in ("question","labels","gold")})
            assert not path.exists()
            run.write(path,dict(id=b["id"],manifest_hash=digest,predictions=predictions))
        print(time.time(),v,"complete",flush=True)
    print("all assigned blocks completed",flush=True)

if __name__=="__main__":
    assert int(os.environ["CUDA_VISIBLE_DEVICES"])==int(sys.argv[1])
    main(int(sys.argv[1]),int(sys.argv[2]))
