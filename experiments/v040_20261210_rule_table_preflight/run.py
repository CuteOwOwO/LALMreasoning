from pathlib import Path
import itertools
import sys
sys.path.append(str(next(Path(__file__).resolve().parent.parent.glob("v038_*"))))
import json

import torch
from engine import Runner,save,sha
from rules import DEV,query_bank

HERE=Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    qs=list(query_bank(["table","example"],DEV))
    runner=Runner([Path(__file__),HERE/"rules.py",HERE/"protocol.md"])
    prepared=runner.prepare(qs)
    records=[]
    for species, k in itertools.product(["dog","cow","blank"],range(2)):
        content={
            "dog":["This is a dog.","The animal in the input is a dog."],
            "cow":["This is a cow.","The animal in the input is a cow."],
            "blank":["","An animal is present."]
        }[species][k]
        records.append(runner.score(dict(sample_id=f"{species}_{k}",modality="text",text=content,concept=species),prepared))
    save(HERE/"queries.json",qs)
    save(HERE/"records.json",records)
    runner.meta["output_sha"]=sha(HERE/"records.json")
    save(HERE/"runtime.json",runner.meta)
    for style in ("table","example"):
        for sp in ("dog","cow","blank"):
            hits=[[],[]]
            for r in records:
                if r["concept"]!=sp:
                    continue
                for q in qs:
                    if q["style"]!=style:
                        continue
                    a,b=r["answers"][q["id"]]["logits"]
                    dog=q["dog"]
                    expected=dog if sp!="cow" else 1-dog
                    hits[q["step"]-1].append(float((b>a)==bool(expected)) if a!=b else .5)
            print(style,sp, [sum(x)/len(x) for x in hits])
if __name__=="__main__":
    main()
