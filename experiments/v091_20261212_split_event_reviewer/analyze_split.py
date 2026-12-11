"""Score the intersections of independently permuted event and reviewer rows."""
import json
from collections import defaultdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v086_*"))))
from analyze import load, grouped, cluster, mean, V85, score


def main():
    d,blocks,rows=load(91)
    cells=grouped(rows,("query","event_position","name_position"),("acc","margin","global_acc"))
    metrics={}
    for mode in ("text","sound"):
        metrics[mode]={}
        for factor,other in (("event_position","name_position"),("name_position","event_position")):
            out={}
            for metric in ("acc","margin","global_acc"):
                matched=defaultdict(dict)
                for r in rows:
                    if r["query"]!=mode:
                        continue
                    expected=r["prefix"].split("Reviewer assignments:\n",1)[1].split("Target:",1)[0].strip().splitlines()
                    assert expected[r["name_position"]].endswith(r["labels"][r["gold"]])
                    key=(r["pair"],r["t"],r[other],r["gold"])
                    pos=r[factor]
                    assert pos not in matched[key]
                    matched[key][pos]=r[metric]
                diffs=defaultdict(list)
                for k,val in matched.items():
                    assert set(val)=={0,1}
                    diffs[k[0]].append(val[1]-val[0])
                out[metric]=cluster({k:mean(v) for k,v in diffs.items()})
            metrics[mode][factor]=out
    base=[]
    original=json.loads((V85/"manifest.json").read_text())["blocks"]
    for i,b in enumerate(original):
        if b["rep"]!=0:
            continue
        assert b["targets"]==blocks[b["pair"]]["targets"]
        predictions=json.loads((V85/f"block_{i:03}.json").read_text())["results"]
        for p in predictions:
            if p["kind"]=="assignment" and p["rules"]=="text":
                base.append(dict(query=p["query"],position=p["t"]^p["order"],**score(p,p)))
    report=dict(n_predictions=len(rows),cells=cells,position_effect=metrics,
                single_table_baseline=grouped(base,("query","position"),("acc","margin","global_acc")))
    content=json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    path=d/"summary.json"
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)

if __name__=="__main__":
    main()
