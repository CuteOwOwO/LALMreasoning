"""Quantify positions and the response to aligned or conflicting text."""
import json
from collections import defaultdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v086_*"))))
from analyze import load, grouped, cluster, mean


def main():
    _,_,base=load(87)
    _,_,rows=load(92)
    keys=("pair","t","order","inv")
    old={tuple(r[k] for k in keys):r for r in base if r["query"]=="sound" and r["reverse"]==0}
    matches=sum([r["logits"]==old[tuple(r[k] for k in keys)]["logits"] for r in rows if r["setting"]=="none"])
    cells=grouped(rows,("setting","position"),("acc","margin","global_acc"))
    pairs=defaultdict(list)
    for r in rows:
        pairs[r["pair"],r["setting"],r["position"]].append(r)
    ids=sorted({r["pair"] for r in rows})
    def estimate(pair,setting,position,name):
        return mean([r[name] for r in pairs[pair,setting,position]])
    effects={}
    for comparison,baseline in (("congruent","neutral"),("conflicting","neutral"),("neutral","none")):
        contrasts={}
        for name in ("acc","margin","global_acc"):
            diffs={p:[estimate(p,comparison,i,name)-estimate(p,baseline,i,name) for i in (0,1)] for p in ids}
            contrasts[name]=dict(first=cluster({p:v[0] for p,v in diffs.items()}),
                                 last=cluster({p:v[1] for p,v in diffs.items()}),
                                 first_minus_last=cluster({p:v[0]-v[1] for p,v in diffs.items()}))
        effects[f"{comparison}/{baseline}"]=contrasts
    content=json.dumps(dict(n_predictions=len(rows),baseline_exact_matches=matches,
                            baseline_comparisons=len(old),cells=cells,effects=effects),
                       indent=2,allow_nan=False)+"\n"
    path=HERE/"summary.json"
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)

if __name__=="__main__":
    main()
