"""Pair isolated AF3 baselines against the previous batched run."""
import importlib.util
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent
previous=next(ROOT.parent.glob("v225_*"))
s=importlib.util.spec_from_file_location("audio_gate_scoring",previous/"analyze.py")
a=importlib.util.module_from_spec(s)
s.loader.exec_module(a)


def rows(path):
    result={}
    for r in map(json.loads,path.read_text().splitlines()):
        key=tuple(r[k] for k in ("source","order","mapping","level"))
        assert key not in result
        result[key]=r
    return result


if __name__=="__main__":
    current=rows(ROOT/"audio_flamingo3"/"predictions.jsonl")
    old=rows(previous/"audio_flamingo3"/"predictions.jsonl")
    assert len(current)==320 and current.keys()==old.keys()
    out={}
    for level,d in ((0,1),(-500,-1),(500,1)):
        keys=[k for k in current if k[-1]==level]
        x=[current[k] for k in keys]
        y=[old[k] for k in keys]
        out[level]=dict(isolated=a.scores(x,d),prior_batch=a.scores(y,d),
                        changed=sum(r["top"]!=s["top"] for r,s in zip(x,y,strict=True)),
                        top_counts=dict(Counter(r["top"] for r in x)))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2)
        f.write("\n")
    print(json.dumps(out,indent=2))
