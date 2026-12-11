"""Score frozen v085 blocks with the unmodified v084 evaluation."""
import argparse
import json
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
V84 = next(HERE.parent.glob("v084_*"))
sys.path.insert(0, str(V84))
import run
from cached_worker import ExtractorCache

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=int, choices=(0,1))
    shard = parser.parse_args().shard
    manifest = HERE/"manifest.json"
    data = json.loads(manifest.read_text())
    resource = run.ensure_gpu_idle()
    run.torch.manual_seed(data["seed"])
    run.np.random.seed(data["seed"])
    model = run.Runner()
    cache = ExtractorCache(model.proc.feature_extractor)
    model.proc.feature_extractor = cache
    files = [manifest,HERE/"DESIGN.md",HERE/"prepare.py",Path(__file__),V84/"run.py",
             V84/"cached_worker.py",*sorted(run.MODEL.glob("*.safetensors"))]
    runtime = dict(resource=resource,host=socket.gethostname(),seed=data["seed"],revision=run.REVISION,
                   torch=run.torch.__version__,transformers=run.transformers.__version__,
                   dtype=str(next(model.net.parameters()).dtype), hashes={str(p):run.sha(p) for p in files})
    report = HERE/f"runtime_{shard}.json"
    if not report.exists():
        run.write(report,runtime)
    for i,b in enumerate(data["blocks"]):
        if i % 2 != shard:
            continue
        path = HERE/f"block_{i:03d}.json"
        if path.exists():
            old = json.loads(path.read_text())
            assert len(old["results"])==64 and old["block"]==b
            continue
        cache.entries.clear()
        results = run.evaluate(model,b["examples"],b["targets"])
        assert len(results)==64
        run.write(path,dict(block=b,results=results))
        print(i,flush=True)

if __name__=="__main__":
    main()
