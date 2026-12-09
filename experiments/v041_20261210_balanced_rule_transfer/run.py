import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
V38=next(HERE.parent.glob("v040_*"))
sys.path.insert(0,str(V38))
sys.path.append(str(next(HERE.parent.glob("v038_*"))))
from engine import Runner,V6,save,sha
from rules import TEST,query_bank


@torch.inference_mode()
def main():
    previous=json.loads((V38/"records.json").read_text())
    dev=json.loads((V38/"queries.json").read_text())
    selected=None
    for style in ("table","example"):
        checks=[]
        for sp in ("dog","cow"):
            for step in (1,2):
                hits=[]
                for r in previous:
                    if r["concept"]==sp:
                        for q in dev:
                            if q["step"]==step and q["style"]==style:
                                p=r["answers"][q["id"]]["selected"][q["dog"] if sp=="dog" else 1-q["dog"]]
                                hits.append(1 if p>.5 else .5 if p==.5 else 0)
                checks.append(sum(hits)/len(hits)>=.8)
        if all(checks):
            selected=style
            break
    assert selected, "No text format passed v040"
    qs=[q for q in query_bank([selected],TEST) if q["step"]==2 or q["swap2"]==0]
    for n,(prompt,stem) in enumerate([
        (" Identify the animal seen or heard in the input.","The animal is a"),
        (" What species does the input name or depict?","The most likely animal is a")
    ]):
        qs.append(dict(id=f"rec{n}",step=0,prompt=prompt,stem=stem,labels=["dog","cat","cow","pig"]))
    rows=[r for r in map(json.loads,(V6/"manifest.jsonl").read_text().splitlines())
          if r["concept"] in ("dog","cow") and r["item"]>=20]
    assert len(rows)==96
    controls=[dict(sample_id=r["id"],modality="text",text=r["text"],concept=r["concept"]) for r in previous]
    inputs=[*controls,*rows]
    runner=Runner([Path(__file__),HERE/"protocol.md",V38/"records.json",V38/"queries.json",V38/"rules.py"])
    prepared=runner.prepare(qs)
    save(HERE/"queries.json",qs)
    out=HERE/"records"
    out.mkdir(exist_ok=True)
    meta_path=HERE/"runtime.json"
    if meta_path.exists():
        assert json.loads(meta_path.read_text())["hashes"]==runner.meta["hashes"]
    else:
        save(meta_path,runner.meta)
    for i,row in enumerate(inputs):
        dest=out/(row["sample_id"]+".json")
        if not dest.exists():
            save(dest,runner.score(row,prepared))
        if i%8==0:
            print(i+1,len(inputs),row["sample_id"],flush=True)
    save(HERE/"complete.json",dict(records={r.name:sha(r) for r in sorted(out.glob("*.json"))}))


if __name__=="__main__":
    main()
