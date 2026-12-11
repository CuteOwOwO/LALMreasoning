"""Independently permute written class rows and their named reviewers."""
from itertools import product
from pathlib import Path
import sys
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v086_*"))))
from prepare import (START,AUDIO,V85,SEED,MODES,NAMES,DESCRIPTIONS,targets_by_pair,
                     assignment,make_job)

def main():
    data=json.loads((V85/"manifest.json").read_text())["blocks"]
    queries=targets_by_pair(data)
    blocks=[]
    for b in data:
        if b["rep"]!=0:
            continue
        pair=b["pair"]
        ts=[x[0] for x in queries[pair]]
        ex=b["examples"]
        jobs=[]
        for t,event_order,name_order,inv,mode in product(range(2),range(2),range(2),range(2),MODES):
            events=(0,1)[::1-2*event_order]
            examples={idx:pos+1 for pos,idx in enumerate(events)}
            names=NAMES[:2][::1-2*inv]
            prefix=START+"Find the example with the same event category as the target. Use the reviewer listed for that example.\nEvent examples:\n"
            for idx in events:
                prefix+=f"Example {examples[idx]}: {DESCRIPTIONS[ex[idx]['category']]}\n"
            prefix+="Reviewer assignments:\n"
            for idx in (0,1)[::1-2*name_order]:
                prefix+=f"Example {examples[idx]}: {names[idx]}\n"
            media=ts[t]
            waves=[dict(path=media["paths"]["sound"],sha=media["sha"]["sound"],mode=mode)] if mode=="sound" else []
            prefix+="Target: "+(AUDIO if waves else media["phrase"])+"\n"
            jobs.append(make_job(prefix,waves,assignment(NAMES[:2]),NAMES[:2],t^inv,t=t,
                                 event_position=t^event_order,name_position=t^name_order,query=mode))
        blocks.append(dict(id=pair,pair=pair,examples=ex,targets=ts,jobs=jobs))
    with (HERE/"jobs.json").open("x") as f:
        json.dump(dict(version=91,seed=SEED,blocks=blocks),f)
        f.write("\n")
    print(len(blocks),sum(len(b["jobs"]) for b in blocks))

if __name__=="__main__":
    main()
