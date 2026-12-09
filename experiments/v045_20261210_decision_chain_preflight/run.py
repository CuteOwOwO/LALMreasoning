import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.append(str(next(HERE.parent.glob("v038_*"))))
from engine import Runner,save,sha
from rules import DEV_LEX,bank

@torch.inference_mode()
def main():
    qs=list(bank(("switch","route"),4,20261210,DEV_LEX))
    model=Runner([Path(__file__),HERE/"rules.py",HERE/"protocol.md"])
    queries=model.prepare(qs)
    rows=[]
    for a in ("dog","cow","cat","crow","blank"):
        for v in range(2):
            content=("" if a=="blank" else (f"This is a {a}." if v==0 else f"The animal represented here is a {a}."))
            rows.append(dict(sample_id=f"control_{a}_{v}",concept=a,modality="text",text=content))
    save(HERE/"queries.json",qs)
    data=[model.score(r,queries) for r in rows]
    save(HERE/"records.json",data)
    model.meta["output_sha"]=sha(HERE/"records.json")
    save(HERE/"runtime.json",model.meta)
    for style in ("switch","route"):
        for a in ("dog","cow","cat","crow","blank"):
            rates=[]
            for depth in (0,1,2,4):
                hits=[]
                for r in data:
                    if r["concept"]!=a:
                        continue
                    for q in qs:
                        if (style,depth)==(q["style"],q["depth"]):
                            gold=q["gold"].get(a,q["gold"]["dog"])
                            p=r["answers"][q["id"]]["selected"][gold]
                            hits.append(1 if p>.5 else .5 if p==.5 else 0)
                rates.append(sum(hits)/len(hits))
            print(style,a,rates)

if __name__=="__main__":
    main()
