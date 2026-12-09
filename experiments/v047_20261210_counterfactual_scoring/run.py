import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
V38=next(HERE.parent.glob("v038_*"))
V46=next(HERE.parent.glob("v046_*"))
sys.path[:0]=[str(V46),str(V38)]
from engine import Runner,save,sha
from tasks import PAIRS


def variants(q):
    a,b=q["labels"]
    for st in ("choice","hypothesis"):
        for inv in (0,1):
            one,two=(a,b) if inv==0 else (b,a)
            if st=="choice":
                p=f" Options: (A) {one}; (B) {two}. Answer A or B."
                stem="The correct option is"
                labels=["A","B"]
            else:
                p=f" Check this claim: the input animal's answer is {one}. Is the claim true? Answer yes or no."
                stem="The claim is"
                labels=["true","false"]
            yield {**q,"id":f"{st}_{inv}_{q['id']}","style":st,"inverse":inv,"base":q["id"],
                   "prompt":q["prompt"]+p,"stem":stem,"labels":labels}


@torch.inference_mode()
def main():
    raw=json.loads((V46/"queries.json").read_text())
    tasks={str(i):[r for q in raw[str(i)] if q["family"]=="direct" for r in variants(q)] for i in range(4)}
    runner=Runner([Path(__file__),HERE/"protocol.md",V46/"queries.json"])
    save(HERE/"queries.json",tasks)
    records=HERE/"records"
    records.mkdir(exist_ok=True)
    save(HERE/"runtime.json",runner.meta)
    for i,pair in enumerate(PAIRS):
        q=runner.prepare(tasks[str(i)])
        for a in (*pair,"blank"):
            if a=="blank":
                examples=["","There is an animal."]
            else:
                examples=[f"This is a {a}.",f"The animal represented here is a {a}.",
                          f"The source animal is a {a}."]
            for j,p in enumerate(examples):
                row=dict(sample_id=f"{i}_{a}_{j}",concept=a,modality="text",text=p)
                name=records/(row["sample_id"]+".json")
                if not name.exists():
                    save(name,runner.score(row,q,batch=12))
        print(i+1,4,flush=True)
    save(HERE/"complete.json",dict(records={p.name:sha(p) for p in sorted(records.glob("*.json"))}))
if __name__=="__main__":
    main()
