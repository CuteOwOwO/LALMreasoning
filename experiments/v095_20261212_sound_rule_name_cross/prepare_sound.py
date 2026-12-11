"""Replace the written rule examples with their fixed natural recordings."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v086_*"))))
from prepare import build

def main():
    v93=next(HERE.parent.glob("v093_*"))
    source=json.loads((v93/"jobs.json").read_text())
    for b in source["blocks"]:
        jobs=[]
        for j in b["jobs"]:
            order=(0,1)[::1-2*j["order"]]
            names=j["labels"][::1-2*j["inv"]]
            p,w=build(b["examples"],names,order,b["targets"][j["t"]],"sound","sound")
            assert len(w)==3 and w[-1]==j["waves"][0]
            jobs.append(dict(j,prefix=p,waves=w))
        b["jobs"]=jobs
    with (HERE/"jobs.json").open("x") as f:
        json.dump(dict(source,version=95),f)
        f.write("\n")
    print(sum(len(b["jobs"]) for b in source["blocks"]))

if __name__=="__main__":
    main()
