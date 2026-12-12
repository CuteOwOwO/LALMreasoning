"""Check exact self-description matches in the better-controlled Omni branch."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from runpy import run_path

import numpy as np

HERE=Path(__file__).resolve().parent
helper=run_path(str(next(HERE.parent.glob("v133_*/analyze.py"))))
V081,V126=helper["V081"],helper["V126"]
V129=next(HERE.parent.glob("v129_*"))
load,recognition,diagnostic=(helper[k] for k in ("load","recognition","diagnostic"))


def main():
    groups=defaultdict(list)
    scores=defaultdict(dict)
    records={}
    prior={f.stem.removesuffix("_sound"):f for f in V081.glob("shard*/*_sound.json")}
    for block,rows in load(V126,"omni"):
        for e,target in enumerate(block["targets"]):
            key=target["id"]
            old=json.loads(prior[key].read_bytes())
            margins=recognition(rows,e)
            rec, probe=diagnostic(old)
            prob=1/(1+np.exp(-np.array([*rec,margins["sound",0],margins["sound",1]])))
            caption=old["free"].strip()
            if not caption or min(prob)<.90:
                continue
            groups[target["category"],caption].append(key)
            records[key]=dict(recognition=prob.tolist(),probe=float(np.mean(probe)),filename=target["esc"])
    for block,rows in load(V129,"omni"):
        for j,r in rows:
            if (j["mode"],j["task"]) != ("sound","direct"):
                continue
            key=block["targets"][j["event"]]["id"]
            gold=j["gold"]
            logits=r["logits"]
            e=gold//2
            margin=np.logaddexp(*logits[2*e:2*e+2])-np.logaddexp(*logits[2*(1-e):2*(1-e)+2])
            name=r["top"].strip().casefold()==j["labels"][gold].casefold()
            scores[key][j["table"],j["row_order"],j["shift"]]=(name,margin)
    report={}
    examples=[]
    for (cat,cap),keys in sorted(groups.items()):
        for a,b in combinations(sorted(keys),2):
            if max(abs(np.array(records[a]["recognition"])-records[b]["recognition"]))>.03:
                continue
            if records[a]["probe"]<records[b]["probe"]:
                a,b=b,a
            xs,ys=[np.array([scores[k][q] for q in sorted(scores[k])]).reshape(2,4,2) for k in (a,b)]
            examples.append(dict(category=cat, description=cap, ids=[a,b],
                                 margins=np.stack([xs.mean(axis=1)[:,1],ys.mean(axis=1)[:,1]]).tolist(),
                                 name_rates=np.stack([xs.mean(axis=1)[:,0],ys.mean(axis=1)[:,0]]).tolist(),
                                 name_disagreement=(xs[:,:,0]!=ys[:,:,0]).mean(axis=1).tolist(),
                                 recordings=[records[a],records[b]]))
    report["pairs"]=len(examples)
    report["n_clips"]=len({k for e in examples for k in e["ids"]})
    report["n_concepts"]=len({e["category"] for e in examples})
    report["mean_name_disagreement"]=np.mean([e["name_disagreement"] for e in examples],axis=0).tolist() if examples else []
    report["by_probe_separation"]=sorted(examples,key=lambda e:-(e["recordings"][0]["probe"]-e["recordings"][1]["probe"]))
    report["same_name_strong_pairwise_advantage"] = int(sum(
        min(np.subtract(*e["name_rates"]))>0 or max(np.subtract(*e["name_rates"]))<0 for e in examples))
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:v for k,v in report.items() if k!="by_probe_separation"})
    print(report["by_probe_separation"][:1])
    print(next((x for x in report["by_probe_separation"] if min(np.subtract(*x["name_rates"]))>0),None))


if __name__=="__main__":
    main()
