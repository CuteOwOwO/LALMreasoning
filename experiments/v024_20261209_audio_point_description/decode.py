"""Decode a single Qwen2-Audio L31 anchor with frozen, previously exported heads."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent / "v006_20261209_trimodal_geometry"
ANIMALS = json.loads((V6/"config.json").read_text())["concepts"]
SOURCES = ["sound","text","tts"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines()]


class Decoder:
    def __init__(self):
        self.heads = {}
        specs = json.loads((V6/"analysis/selected_probe_exports.json").read_text())
        for field,task,names in [("animal","concept_all",ANIMALS),("source","modality",SOURCES)]:
            spec = next(s for s in specs if s["task"]==task and s["layer"]==31 and s["view"]=="anchor")
            p = V6/"analysis"/spec["file"]
            assert sha(p)==spec["sha256"]
            with np.load(p,allow_pickle=False) as h:
                self.heads[field] = (h["weights"],h["bias"],[names[i] for i in h["classes"]])

    def read(self,z):
        x = np.asarray(z,dtype="float64")
        if x.shape!=(4096,) or not np.isfinite(x).all():
            raise ValueError("Expected one finite 4096-dimensional layer-31 anchor.")
        result = {}
        for field,(w,b,names) in self.heads.items():
            scores = x@w+b
            result[field] = names[int(scores.argmax())]
            result[field+"_scores"] = dict(zip(names,scores.tolist()))
        return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("point",type=Path)
    args=ap.parse_args()
    print(json.dumps(Decoder().read(np.load(args.point,allow_pickle=False)),indent=2))
