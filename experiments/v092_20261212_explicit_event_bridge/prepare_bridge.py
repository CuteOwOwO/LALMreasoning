"""Freeze a prospective prompt intervention with congruent and conflicting event labels."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
V87=next(HERE.parent.glob("v087_*"))
V81=next(HERE.parent.glob("v081_*"))
import sys
sys.path.insert(0,str(V81))
from common import DESCRIPTIONS


def main():
    original=json.loads((V87/"jobs.json").read_text())
    blocks=[]
    for b in original["blocks"]:
        results=[]
        for j in b["jobs"]:
            if j["query"]!="sound" or j["reverse"]!=0:
                continue
            t=j["t"]
            categories=[x["category"] for x in b["targets"]]
            notes={"none":None,"neutral":"an environmental sound",
                   "congruent":DESCRIPTIONS[categories[t]],"conflicting":DESCRIPTIONS[categories[1-t]]}
            for key,note in notes.items():
                suffix=f"Target description: {note}.\n" if note is not None else ""
                results.append(dict(j,prefix=j["prefix"]+suffix,setting=key,position=t^j["order"]))
        assert len(results)==32
        blocks.append(dict(b,jobs=results))
    with (HERE/"jobs.json").open("x") as f:
        json.dump(dict(original,version=92,blocks=blocks),f)
        f.write("\n")
    print(len(blocks),sum(len(b["jobs"]) for b in blocks))

if __name__=="__main__":
    main()
