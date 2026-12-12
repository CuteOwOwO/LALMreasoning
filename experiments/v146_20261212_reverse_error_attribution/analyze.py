"""Determine where reverse prompts go wrong using logically equivalent forms."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load


def main():
    stats = defaultdict(list)
    switches = defaultdict(list)
    for b, items in load(next(HERE.parent.glob("v142_*")), "omni"):
        res = {}
        for j,r in items:
            if j["mode"]=="silence":
                continue
            task, mode, event, row, shift = (j[k] for k in ("task","mode","event","row_order","shift"))
            assert len(set(j["labels"]))==4
            labels = [name.casefold() for name in j["labels"]]
            name = r["top"].strip().casefold()
            pred = labels.index(name) if name in labels else -1
            res[task,mode,event,row,shift] = (pred,j["gold"],labels)
        for (task,mode,e,row,shift),(p,gold,labels) in res.items():
            d, direct_gold, baseline_labels = res["direct",mode,e,row,shift]
            assert labels==baseline_labels
            stats[task,mode,b["pair"]].append((p==gold,p==direct_gold,p==d and p>=0,p>=0 and p%2==shift,p<0))
            if e==0:
                other,gold_other,_ = res[task,mode,1,row,shift]
                switches[task,mode,b["pair"]].append((p==gold and other==gold_other,p!=other,
                                                      p==2*0+shift and other==2*1+shift))
    results={"rows":{},"event_switches":{}}
    for op,mode in sorted({(t,m) for t,m,p in stats}):
        k=op+"/"+mode
        sample = [v for (t,m,p),v in stats.items() if (t,m)==(op,mode)]
        row = np.mean([np.mean(v,axis=0) for v in sample],axis=0)
        results["rows"][k] = dict(zip(("goal","direct_gold","actual_direct","correct_shift","outside"),row),
                                 n=sum(map(len,sample)))
        sample = [v for (t,m,p),v in switches.items() if (t,m)==(op,mode)]
        row = np.mean([np.mean(v,axis=0) for v in sample],axis=0)
        results["event_switches"][k] = dict(zip(("both_goal","answer_changes","both_direct"),row),
                                           n=sum(map(len,sample)))
    (HERE/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    main()
