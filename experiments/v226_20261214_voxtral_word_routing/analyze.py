"""Paired held-out contrasts for Voxtral audio-to-text mediation."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def main():
    files=sorted((ROOT/"heldout").glob("*.json"))
    assert len(files)==16
    wins=defaultdict(list)
    rows=defaultdict(dict)
    selection=json.loads((ROOT/"selection.json").read_text())
    reference=next(ROOT.parent.glob("v225_*"))/"voxtral"/"predictions.jsonl"
    ref={(str(int(r["source"].removeprefix("pair"))).zfill(2),r["order"],r["mapping"]):r
         for r in map(json.loads,reference.read_text().splitlines())}
    for file in files:
        raw=json.loads(file.read_text())
        assert max(raw["checks"].values())==0.
        for r in raw["rows"]:
            key=r["source"],r["order"],r["mapping"]
            assert key not in rows[r["arm"]]
            assert r["start"] == (-1 if r["arm"] in ("X","Y") else selection["start"])
            rows[r["arm"]][key]=r
    keys=sorted(rows["X"])
    assert len(keys)==64 and all(set(entries)==set(keys) for entries in rows.values())
    sign=np.array([(-1)**(k[1]+k[2]) for k in keys])
    top={k:np.array([v[x]["top"] for x in keys]) for k,v in rows.items()}
    value={k:np.array([v[x]["logits"][0]-v[x]["logits"][1] for x in keys])*sign for k,v in rows.items()}
    eligible=(top["X"]==np.where(sign>0,"A","B"))&(top["Y"]==np.where(sign>0,"B","A"))
    assert all(rows["X"][k]["top"]==ref[k]["top"] for k in keys)
    recheck=max(abs(a-b) for k in keys for a,b in zip(rows["X"][k]["logits"],ref[k]["logits"],strict=True))
    boot=np.random.default_rng(2261214).integers(16,size=(2000,16))
    def info(values):
        s=values.reshape(16,4).mean(1)
        return dict(mean=float(s.mean()),ci=np.quantile(s[boot].mean(1),[.025,.975]).tolist())
    results={k:dict(margin=info(v),shift=info(value["X"]-v),
                    flips=int((eligible&(top[k]==top["Y"])).sum())) for k,v in value.items()}
    result=dict(window=selection,eligible=int(eligible.sum()), heldout=results,
        max_native_score_difference=recheck,text_minus_direct=info(value["answer"]-value["after_audio"]))
    with (ROOT/"summary.json").open("x") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(result)


if __name__=="__main__":
    main()
