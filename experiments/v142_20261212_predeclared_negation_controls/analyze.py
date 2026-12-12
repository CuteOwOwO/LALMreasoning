"""Score equivalent answer mappings, contrasting explicit and compiled reversal."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v122_*"))))
from cohort import load


def odds(logits, gold):
    return float(np.logaddexp(*logits[2*gold:2*gold+2]) -
                 np.logaddexp(*logits[2*(1-gold):2*(1-gold)+2]))


def main():
    outcomes = defaultdict(list)
    controls = defaultdict(list)
    by_source = defaultdict(list)
    pair_id = {}
    for b, items in load(HERE,"omni"):
        silence = {}
        for j, r in items:
            if j["mode"]=="silence":
                silence[j["task"], j["row_order"], j["shift"]] = r["logits"]
        for j,r in items:
            if j["mode"]=="silence":
                continue
            gold = j["gold"]
            row = gold//2
            task,mode = j["task"],j["mode"]
            margin = odds(r["logits"],row)
            blank = odds(silence[task,j["row_order"],j["shift"]],row)
            top = r["top"].strip().casefold() == j["labels"][gold].casefold()
            outcomes[task,mode,b["pair"]].append([top,margin>0,margin-blank])
            if blank < 0:
                controls[task,mode].append(margin>0)
            target = b["targets"][j["event"]]
            pair_id[target["id"]] = target["category"]
            if mode == "sound":
                by_source[target["id"],task].append(margin-blank)
    result={"accuracy":{}, "sound_ranking_across_forms":{}}
    for op,mode in sorted({(o,m) for o,m,p in outcomes}):
        rows=np.asarray([np.mean(v,axis=0) for (o,m,p),v in outcomes.items() if (o,m)==(op,mode)])
        rng=np.random.default_rng(1421212)
        interval=np.quantile(rows[rng.integers(len(rows),size=(5000,len(rows)))].mean(axis=1),[.025,.975],axis=0)
        result["accuracy"][f"{op}/{mode}"] = dict(zip(("name","row","lift"),rows.mean(axis=0)),
                    ci=interval.T.tolist(), rescue=float(np.mean(controls[op,mode])), n_rescue=len(controls[op,mode]))
    ids=sorted(pair_id)
    ii,jj=np.asarray([q for c in set(pair_id.values()) for q in combinations(
        [i for i,k in enumerate(ids) if pair_id[k]==c],2)]).T
    for op,alt in combinations(sorted({o for i,o in by_source}),2):
        a,b=[np.array([np.mean(by_source[k,o]) for k in ids]) for o in (op,alt)]
        count=np.sign(a[ii]-a[jj])*np.sign(b[ii]-b[jj])
        result["sound_ranking_across_forms"][op+"/"+alt]=float(np.mean((1+count)/2))
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
