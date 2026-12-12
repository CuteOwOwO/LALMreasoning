"""Summarize finished blocks after the automatic multi-token recovery."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V96=next(ROOT.glob("v096_*"))
sys.path.insert(0,str(V96))
from collections import defaultdict
from analyze_campaign import collect, contrast, write, METRICS, mean, grouped

def main():
    results={}
    main_rows={}
    control=[]
    counterfactual=[]
    for version in [*range(96,115),116,117,118]:
        report,rows=collect(version) if version not in (116,118) else (json.loads((next(ROOT.glob(f"v{version:03d}_*"))/"summary.json").read_text()),[])
        d=next(ROOT.glob(f"v{version:03d}_*"))
        runtime=[json.loads(x.read_text()) for x in sorted(d.glob("runtime_*.json"))]
        assert {x["shard"] for x in runtime}=={0,1}
        for record in runtime:
            for key,digest in record["hashes"].items():
                p=Path(key) if key.startswith("/") else d/key
                # Remote checkpoint files and shared sources are tracked in runtime.
                if p.suffix==".safetensors":
                    continue
                assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,(key,version)
        results[str(version)]=report["n_predictions"]
        if version==96:
            control=rows
        elif version==112:
            counterfactual=rows
        if 98<=version<=106:
            main_rows[rows[0]["rule"],rows[0]["target"]]=rows
    comparisons={}
    for rule in ("text","sound","tts"):
        for target in ("sound","tts"):
            for voice in ("slt","awb"):
                for split in ("new","reused"):
                    comparisons[f"{rule}/{target}/{voice}/{split}"]={
                        k:contrast(main_rows,voice,(rule,"text"),(rule,target),split,k) for k in METRICS}
    keys=("block","t","order","question_route","target")
    baseline={tuple(r[k] for k in keys):r for target in ("text","sound")
              for r in main_rows["text",target] if r["inv"]==0}
    response=defaultdict(list)
    for row in counterfactual:
        old=baseline[tuple(row[k] for k in keys)]
        assert old["gold"]==1-row["gold"] and old["labels"]==row["labels"]
        response[row["target"],row["question_route"]].append(old["strict"] and row["strict"])
    flips={f"{t}/{q}":dict(n=len(v),both_correct=mean(v)) for (t,q),v in response.items()}
    report=dict(versions=results,count=sum(results.values()),failed_version=115,comparisons=comparisons,
                instruction=grouped(control,("question_route",),METRICS),counterfactual=flips)
    write(V96/"recovered_campaign_summary.json",report)
    print("Audited",report["count"],"predictions")

if __name__=="__main__":
    main()
