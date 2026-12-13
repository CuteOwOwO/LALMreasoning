"""Slot-specific pitch transfer on the frozen v188 permutations."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v188_*"))
spec = importlib.util.spec_from_file_location("v188_routes_analysis_parent", PARENT/"analyze.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
ARMS = ("all","answer","other_text","after_audio","before_or_between_audio","audio_only")


def main():
    scores,keys,L,clean,boot,_ = p.clean_only()
    valid = [
        clean[(*k,"X",L)]["top"] == (32,33)[k[1]^k[2]]
        and clean[(*k,"Y",L)]["top"] == (32,33)[1^k[1]^k[2]]
        for k in keys
    ]
    rows = []
    sizes = None
    for i in range(32):
        b = p.read(ROOT/"results"/f"{i:03}.json")
        assert max(b["checks"].values()) == 0.
        if sizes is None:
            sizes = b["query_sizes"]
        assert sizes == b["query_sizes"]
        rows.extend(b["rows"])
    idx = p.indexed(rows, lambda r:(r["source"],r["order"],r["mapping"],r["donor"],r["arm"]))
    assert len(idx) == 64*4*2*len(ARMS)
    out,vals = {},{}
    for c in ("Y","C"):
        for a in ARMS:
            pred = [idx[(*k,c,a)] for k in keys]
            x = p.margins(pred)
            vals[c,a] = x
            out[c+"_"+a] = dict(S=p.info(x,boot), flips=int(sum(v and r["top"]==clean[(*k,"Y",L)]["top"]
                                     for k,r,v in zip(keys,pred,valid,strict=True))), eligible=int(sum(valid)))
    summary = dict(row_count=len(rows), query_sizes=sizes, conds=out, clean_X=p.info(scores["X"],boot),
                   Y_answer_minus_other_text=p.info(vals["Y","answer"]-vals["Y","other_text"],boot))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2)
        f.write("\n")
    for label,row in out.items():
        print(label,round(row["S"]["mean"],4),row["S"]["ci"],row["flips"],row["eligible"])


if __name__ == "__main__":
    main()
