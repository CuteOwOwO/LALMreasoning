"""Report the replication across all targets and predefined recognition strata."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
V96=next(HERE.parent.glob("v096_*"))
sys.path.insert(0,str(V96))
from analyze_campaign import load, contrast, grouped, write, METRICS


def main():
    d,blocks,rows=load(116)
    index={b["id"]:b for b in blocks}
    stats={}
    for label in ("all","recognized","matched"):
        sel=[r for r in rows if label=="all" or index[r["block"]]["recognition"][r["t"]][label]]
        if not sel:
            continue
        for r in sel:
            r["split"]=label
        arms={("text",m):[r for r in sel if r["target"]==m] for m in ("text","sound")}
        stats[label]=dict(n_predictions=len(sel),targets=len({(r["block"],r["t"]) for r in sel}),
            pairs=len({r["pair"] for r in sel}),target_weighted=grouped(sel,("target","question_route"),METRICS),cells=grouped(sel,("target","question_route","position"),METRICS),
            effects={voice:{m:contrast(arms,voice,("text","text"),("text","sound"),label,m)
                            for m in METRICS} for voice in ("slt","awb")})
    result=dict(n_predictions=len(rows),strata=stats)
    write(d/"summary.json",result)
    print(json.dumps({k:v["targets"] for k,v in stats.items()}),flush=True)

if __name__=="__main__":
    main()
