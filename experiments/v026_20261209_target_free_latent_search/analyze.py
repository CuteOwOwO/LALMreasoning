"""Strict lexically held-out naming check; outputs are not ground truth."""
import hashlib
import json
import re
import string
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
GENERIC=set("sound sounds audio source unknown noise none nothing something object input clip recording animal thing english noun word a an the yes no it i".split())


def normalize(s):
    text=s.lower().strip().strip(string.punctuation+" \n\t")
    text=re.sub(r"^(a|an|the)\s+","",text)
    return text if re.fullmatch("[a-z]+",text) else None


def main():
    meta=json.loads((HERE/"runtime.json").read_text())
    assert meta["status"]=="complete"
    for file,digest in meta["artifact_hashes"].items():
        assert hashlib.sha256((HERE/file).read_bytes()).hexdigest()==digest
    data={}
    for line in (HERE/"responses.jsonl").read_text().splitlines():
        r=json.loads(line)
        key=(r["arm"],r["index"],r["question"])
        assert key not in data
        data[key]=r["reply"]
    assert len(data)==210
    def replies(arm,i):
        return [normalize(data[arm,i,q]) for q in range(5)]
    out={}
    for arm in ["initial","walk","optimized","zero","dog","bell"]:
        entries=[]
        for i in range(8 if arm in ("optimized","initial","walk") else 1):
            names=replies(arm,i)
            name=names[0] if names[0]==names[1] else None
            valid=bool(name and name not in GENERIC)
            jitter=replies("jitter",i) if arm=="optimized" else []
            stable=bool(valid and names[2:].count(name)>=2)
            blank=replies("zero",0)[2:].count(name) if valid else 0
            same_else=[j for j in range(8) if j!=i and valid and replies("optimized",j)[2:].count(name)>=2] if arm=="optimized" else []
            passed=bool(arm=="optimized" and stable and jitter[2:].count(name)>=2 and blank<2)
            entries.append(dict(index=i,normalized=names,name=name,valid_candidate=valid,heldout_naming=stable,
                                jitter_names=jitter,other_points_with_name=same_else,blank_hits=blank,passes=passed,
                                feature=data[arm,i,5]))
        out[arm]=entries
    trace=list(map(json.loads,(HERE/"trace.jsonl").read_text().splitlines()))
    assert [r["step"] for r in trace]==list(range(33))
    report=dict(start=trace[0],end=trace[-1],maximum_nats=float(np.log(8)),entries=out,
                candidates=sorted({r["name"] for r in out["optimized"] if r["passes"]}),
                distinct_names_required=2,records=len(data))
    (HERE/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(trace[0],trace[-1])
    for k,v in out.items():
        print(k,[(r["name"],r["normalized"][2:],r["passes"]) for r in v])
    print("candidates",report["candidates"])


if __name__=="__main__":main()
