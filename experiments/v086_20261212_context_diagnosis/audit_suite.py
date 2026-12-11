"""Verify exact frozen job counts, raw result identities, and provenance."""
from hashlib import sha256
import json
from pathlib import Path

from analyze import ROOT, load


def main():
    report={}
    for version in [*range(86,94),95]:
        d,blocks,rows=load(version)
        runtime=[json.loads((d/f"runtime_{i}.json").read_text()) for i in range(2)]
        assert runtime[0]["hashes"]==runtime[1]["hashes"]
        assert runtime[0]["revision"]==runtime[1]["revision"]
        assert len(list(d.glob("block_*.json")))==len(blocks)
        for key,digest in runtime[0]["hashes"].items():
            if key.endswith(".safetensors"):
                continue
            p=Path(key) if key.startswith("/") else d/key
            assert sha256(p.read_bytes()).hexdigest()==digest,(version,key)
        report[str(version)]=dict(predictions=len(rows),blocks=len(blocks),revision=runtime[0]["revision"],
                                  manifest=runtime[0]["hashes"]["jobs.json"],hashes_verified=True)
    result=dict(versions=report,total=sum(v["predictions"] for v in report.values()))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
