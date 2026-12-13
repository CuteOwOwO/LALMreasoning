"""Compare semantic roles with physically matched windows after reordering."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=next(ROOT.parent.glob("v204_*"))
ANALYZE=next(ROOT.parent.glob("v188_*/analyze.py"))
spec=importlib.util.spec_from_file_location("v188_order_analysis",ANALYZE)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
LAYOUTS=("mapping_first","instruction_first")
ARMS=("post","qm","qi")


def main():
    sources=p.read(OLD/"sources.json")["ids"]
    keys=[(s,o,m) for s in sources for o,m in p.PERMUTATIONS]
    assert len(keys)==96
    pos=None
    rows=[]
    for b in range(12):
        packet=p.read(ROOT/"results"/f"{b:03}.json")
        assert max(packet["checks"].values())==0.
        assert not pos or pos==packet["indices"]
        pos=packet["indices"]
        rows.extend(packet["rows"])
    idx=p.indexed(rows,lambda r:(r["source"],r["order"],r["mapping"],r["layout"],r["donor"],r["arm"]))
    assert len(idx)==1728
    boot=np.random.default_rng(2071214).integers(0,24,(2000,24))
    base,results,contrast = {},{},{}
    for layout in LAYOUTS:
        clean={c:[idx[(*k,layout,c,"clean_"+c)] for k in keys] for c in "XYC"}
        base[layout]={c:p.info(p.margins(v),boot) for c,v in clean.items()}
        eligible=[x["top"]==(32,33)[k[1]^k[2]] and y["top"]==(32,33)[1^k[1]^k[2]]
                  for k,x,y in zip(keys,clean["X"],clean["Y"],strict=True)]
        scores={}
        results[layout]={}
        for c in "YC":
            for a in ARMS:
                pred=[idx[(*k,layout,c,a)] for k in keys]
                s=p.margins(pred)
                scores[c,a]=s
                flips=sum(ok and z["top"]==y["top"] for z,y,ok in zip(pred,clean["Y"],eligible,strict=True))
                results[layout][c+"_"+a]=dict(S=p.info(s,boot),flips=flips,eligible=sum(eligible))
        contrast[layout]=p.info(scores["Y","qm"]-scores["Y","qi"],boot)
    baseline=all(m[c]["n_positive"]>=16 for m in base.values() for c in ("X","C"))
    gate=(baseline and all(d["ci"][1]<0 for d in contrast.values())
          and all(x["C_qm"]["S"]["mean"]>0 for x in results.values()))
    data=dict(baseline=base,conditions=results,paired_QM_minus_QI=contrast,
              baseline_pass=baseline,role_pass=gate,indices=pos,row_count=len(rows))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
    for layout in LAYOUTS:
        print(layout, "baselines",[base[layout][c]["n_positive"] for c in ("X","C")], "contrast",contrast[layout])
        for a,d in results[layout].items():
            print(a,round(d["S"]["mean"],5),d["S"]["ci"],d["flips"],d["eligible"])
    print("baseline passes",baseline,"role passes",gate)


if __name__=="__main__":
    main()
