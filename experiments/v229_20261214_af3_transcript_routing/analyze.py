"""Measure routing of the first divergent transcription token."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def main():
    files=sorted((ROOT/"heldout").glob("*.json"))
    assert len(files)==16
    records=defaultdict(dict)
    labels={}
    window=json.loads((ROOT/"selection.json").read_text())["window"]
    for file in files:
        item=json.loads(file.read_text())
        assert max(item["checks"].values())==0.
        for row in item["rows"]:
            key=row["source"],row["order"]
            assert row["start"]==(-1 if row["arm"] in ("X","Y") else window[0])
            assert key not in records[row["arm"]]
            labels[key]=item["candidate_ids"]
            records[row["arm"]][key]=row
    keys=sorted(labels)
    assert len(keys)==32 and all(set(x)==set(keys) for x in records.values())
    orders=np.array([order for _,order in keys])
    orientation=(-1)**orders
    d={arm:np.array([data[key]["logits"][0]-data[key]["logits"][1] for key in keys])*orientation
       for arm,data in records.items()}
    top={arm:np.array([data[key]["top_id"] for key in keys]) for arm,data in records.items()}
    x_id=np.array([labels[key][key[1]] for key in keys])
    y_id=np.array([labels[key][1-key[1]] for key in keys])
    eligible=(d["X"]>0)&(d["Y"]<0)
    eligible_top=(top["X"]==x_id)&(top["Y"]==y_id)
    bootstrap=np.random.default_rng(2291214).integers(16,size=(2000,16))
    def describe(a):
        means=a.reshape(16,2).mean(1)
        return dict(mean=float(means.mean()),ci=np.quantile(means[bootstrap].mean(1),[.025,.975]).tolist())
    summary=dict(window=window, eligible=int(eligible.sum()), eligible_top=int(eligible_top.sum()),
        gate=dict(first=int((d["X"][orders==0]>0).sum()),second=int((d["X"][orders==1]>0).sum()),
                  paired_ranking=int((d["X"].reshape(16,2).mean(1)>0).sum())),
        contrast=describe(d["answer"]-d["after_audio"]),
        arms={a:dict(margin=describe(v),shift=describe(d["X"]-v),
                     flips=int((eligible&(v<0)).sum()),top_flips=int((eligible_top&(top[a]==y_id)).sum()),
                     correct_x=int((top[a]==x_id).sum()),correct_y=int((top[a]==y_id).sum()),
                     sources_y=int((v.reshape(16,2).mean(1)<0).sum()))
              for a,v in d.items()})
    with (ROOT/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2)
        f.write("\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
