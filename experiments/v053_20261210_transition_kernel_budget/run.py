import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
V38=next(HERE.parent.glob("v038_*"))
V46=next(HERE.parent.glob("v046_*"))
V51=next(HERE.parent.glob("v051_*"))
sys.path[:0]=[str(V38),str(V46)]
from engine import Runner,save,sha


def tasks():
    out=[]
    for stage,root in (("dev",V46),("test",V51)):
        programs=json.loads((root/"queries.json").read_text())["0"]
        if stage=="test":
            qs=[q for q in programs if q["inverse"]==0 and q["swap"]==0]
        else:
            qs=[q for q in programs if q["family"]=="direct" and q["swap"]==0]
        template=[q for q in qs if q["depth"]==4]
        assert len(template)==(4 if stage=="dev" else 3)
        for q in template:
            rules=[l for l in q["prompt"].splitlines() if l.startswith("Table ")]
            assert len(rules)==4
            for i,line in enumerate(rules):
                first,second=line.split(": ",1)[1].split("; ")
                l,r=first.split(" -> ")
                a,b=second.split(" -> ")
                source=[l,a]
                # Retain canonical destination order rather than the current transition's row order.
                dest=[r,b][::(-1 if q["flips"][i] else 1)]
                assert (dest==[r,b]) == (q["flips"][i]==0)
                for inv in (0,1):
                    for swap in (0,1):
                        z=dest[::(-1 if inv else 1)]
                        rows=f"{l} -> {dest[q['flips'][i]^swap]}; {a} -> {dest[1^q['flips'][i]^swap]}"
                        prompt=(f" In this example, square -> hill and round -> sky. A square maps to hill."
                                f" Now use only this lookup table: {rows}."
                                f" Which is the next label for the current label in the input?"
                                f" (A) {z[0]}; (B) {z[1]}.")
                        out.append(dict(id=f"{stage}_{q['ep']}_{i}_{swap}_{inv}",ep=q["ep"],step=i,swap=swap,
                                        inverse=inv,stage=stage,prompt=prompt,stem="The correct option is",
                                        labels=["A","B"],source=source,dest=dest,flip=q["flips"][i]))
    return out


@torch.inference_mode()
def main():
    qs=tasks()
    runner=Runner([Path(__file__),HERE/"protocol.md",V46/"queries.json",V51/"queries.json"])
    symbols=sorted({w for q in qs for w in q["source"]})
    save(HERE/"queries.json",qs)
    rows=[]
    for word in [*symbols,"blank0","blank1"]:
        control=word.startswith("blank")
        text="The current label is "+word+"." if not control else "" if word=="blank0" else "A current label is present."
        r=dict(sample_id=word,concept=word,modality="text",text=text)
        q=qs if control else [q for q in qs if word in q["source"]]
        rows.append(runner.score(r,runner.prepare(q),batch=12))
        print(word,len(q),flush=True)
    save(HERE/"records.json",rows)
    runner.meta["record_sha"]=sha(HERE/"records.json")
    save(HERE/"runtime.json",runner.meta)


if __name__=="__main__":
    main()
