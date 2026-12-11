"""Compare the within-task position gaps under written and sound rules."""
from collections import defaultdict
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v086_*"))))
from analyze import load, grouped, cluster, mean


def main():
    _,_,text=load(93)
    d,_,sound=load(95)
    buckets=defaultdict(list)
    fields=("block","t","order","inv","reverse","name_set")
    for a,b in zip(text,sound,strict=True):
        assert tuple(a[k] for k in fields)==tuple(b[k] for k in fields)
        assert a["question"]==b["question"] and a["waves"][-1]==b["waves"][-1]
        assert a["gold"]==b["gold"]
        for mode,r in (("text",a),("sound",b)):
            buckets[mode,r["pair"],r["name_set"],r["reverse"],r["position"]].append(r)
    names=sorted({r["name_set"] for r in sound})
    pairs=sorted({r["pair"] for r in sound})
    effects={}
    for metric in ("acc","margin","global_acc"):
        def gap(mode,p,n,r):
            a,b=[mean([x[metric] for x in buckets[mode,p,n,r,i]]) for i in (0,1)]
            return b-a
        effects[metric]=dict(conditions={
            f"{n}/{r}":{
                "text":cluster({p:gap("text",p,n,r) for p in pairs}),
                "sound":cluster({p:gap("sound",p,n,r) for p in pairs}),
                "text_minus_sound":cluster({p:gap("text",p,n,r)-gap("sound",p,n,r) for p in pairs}),
            } for n in names for r in (0,1)}, averaged={
            mode:cluster({p:mean([gap(mode,p,n,r) for n in names for r in (0,1)]) for p in pairs})
            for mode in ("text","sound")})
        effects[metric]["averaged"]["text_minus_sound"]=cluster({
            p:mean([gap("text",p,n,r)-gap("sound",p,n,r) for n in names for r in (0,1)]) for p in pairs})
    report=dict(n_predictions=len(sound),effects=effects,
                sound_cells=grouped(sound,("name_set","reverse","position"),("acc","margin","global_acc")))
    output=json.dumps(report,indent=2,allow_nan=False)+"\n"
    path=d/"summary.json"
    if path.exists():
        assert path.read_text()==output
    else:
        path.write_text(output)

if __name__=="__main__":
    main()
