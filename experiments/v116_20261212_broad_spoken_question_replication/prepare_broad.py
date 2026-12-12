"""Test held-out natural recordings with wider class coverage than recognition matching allows."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
V96=next(HERE.parent.glob("v096_*"))
sys.path.insert(0,str(V96))
from prepare_campaign import V81,V84,V85,SEED,SPEECH,assignment_jobs,old_signature,match

def main():
    actual=json.loads((V96/"speech_manifest.json").read_text())
    SPEECH.update(actual)
    common=json.loads((V96/"cohort.json").read_text())
    prior=json.loads((V85/"manifest.json").read_text())["blocks"]
    used={r["source"] for b in common+prior for r in b["examples"]+b["targets"]}
    for path in V84.glob("block_*.json"):
        b=json.loads(path.read_text())
        used.update(r["source"] for r in b["examples"]+b["targets"])
    v89=next(HERE.parent.glob("v089_*"))
    used.update(r["source"] for b in json.loads((v89/"jobs.json").read_text())["blocks"] for r in b["targets"])
    examples={b["pair"]:b["examples"] for b in prior}
    available=defaultdict(list)
    rows=json.loads((V81/"manifest.json").read_text())
    for row in sorted(rows,key=lambda r:sha256(f"broad/{SEED}/{r['id']}".encode()).digest()):
        category=row["category"]
        if row["source"] not in used and row["fold"] in (2,3,4,5) and len(available[category])<10:
            available[category].append(row)
            used.add(row["source"])
    blocks=[]
    for pair,ex in examples.items():
        for same in zip(*(available[r["category"]] for r in ex)):
            b=dict(id=len(blocks),pair=pair,split="new",examples=ex,targets=same)
            sigs=[[old_signature(r,m) for m in ("sound","text")] for r in same]
            evidence=[dict(recognized=all(x["recognized"] and x["free_ok"] for x in s),matched=bool(match(*s))) for s in sigs]
            items=assignment_jobs(98,b)+assignment_jobs(99,b)
            blocks.append(dict(b,jobs=items,recognition=evidence))
    assert actual==SPEECH
    data=dict(version=116,seed=SEED,blocks=blocks)
    with (HERE/"jobs.json").open("x") as out:
        json.dump(data,out)
        out.write("\n")
    print(len(blocks),len({b["pair"] for b in blocks}),2*len(blocks),sum(len(b["jobs"]) for b in blocks))

if __name__=="__main__":
    main()
