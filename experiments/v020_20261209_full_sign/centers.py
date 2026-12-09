"""Re-evaluate the earlier nearest-text diagnostic for the full-sign experiment."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
V17=next(HERE.parent.glob("v017_*"))
sys.path.insert(0,str(V17))
from geometry import V6, read_rows, sha, unit

rows=read_rows(V6/"manifest.jsonl")
ix={r["sample_id"]:r for r in read_rows(V6/"features_index.jsonl")}
classes=sorted({r["concept"] for r in rows})
masks={"identity":[],**json.loads((HERE/"masks.json").read_text())}
values={}
for r in rows:
    feature=ix[r["sample_id"]]
    assert sha(feature["feature_path"])==feature["feature_sha256"]
    values[r["sample_id"]]=np.load(feature["feature_path"],mmap_mode="r")[0,1].astype("float64")
def centers(mode):
    return np.stack([np.mean([values[r["sample_id"]] for r in rows if
                              (r["split"],r["concept"],r["modality"])==("train",c,mode)],axis=0) for c in classes])
ref=centers("text")
ref=unit(ref-ref.mean(0))
metrics={}
old=json.loads((V17/"geometry.json").read_text())["modes"]
for mode in ("sound","tts"):
    test=[r for r in rows if r["split"]=="test" and r["modality"]==mode]
    gold=np.array([classes.index(r["concept"]) for r in test])
    source=unit(np.stack([values[r["sample_id"]] for r in test])-centers(mode).mean(0))
    base=source@ref.T
    out={}
    for key,dims in masks.items():
        a,b=source.copy(),ref.copy()
        a[:,dims]*=-1
        b[:,dims]*=-1
        scores=a@ref.T
        assert np.array_equal((a@b.T).argmax(1),base.argmax(1))
        if key=="negate":
            assert np.array_equal(scores.argmax(1),base.argmin(1))
        out[key]=dict(audio_only=int(np.sum(scores.argmax(1)==gold)),
                      both=int(np.sum((a@b.T).argmax(1)==gold)),n=len(test))
    assert out["identity"]["audio_only"]==old[mode]["metrics"]["test"]["identity"]["top1"]
    metrics[mode]=out
path=HERE/"centers.json"
assert not path.exists()
path.write_text(json.dumps(metrics,indent=2)+"\n")
print(metrics)
