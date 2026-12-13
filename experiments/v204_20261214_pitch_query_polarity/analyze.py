"""Evaluate query reversal using common source resamples."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v188_*"))
spec = importlib.util.spec_from_file_location("v188_polarity_analysis", PARENT/"analyze.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def main():
    data = p.read(ROOT/"sources.json")
    keys = [(src,o,m) for src in data["ids"] for o,m in p.PERMUTATIONS]
    assert len(keys) == 96
    blocks = [p.read(ROOT/"results"/f"{i:03}.json") for i in range(12)]
    rows = [r for b in blocks for r in b["rows"]]
    assert max(max(b["endpoint_errors"].values()) for b in blocks) == 0.
    idx = p.indexed(rows,lambda r:(r["source"],r["order"],r["mapping"],r["question"],r["arm"]))
    assert len(idx) == 960
    boot = np.random.default_rng(2041214).integers(0,24,(2000,24))
    arms = ("clean_X","clean_Y","clean_C","Y_mid","C_mid")
    scores, metrics = {},{}
    for polarity, name in enumerate(("higher","lower")):
        metrics[name] = {}
        valid = [
            idx[(*key,name,"clean_X")]["top"] == (32,33)[key[1]^key[2]^polarity]
            and idx[(*key,name,"clean_Y")]["top"] == (32,33)[1^key[1]^key[2]^polarity]
            for key in keys
        ]
        for arm in arms:
            pred = [idx[(*key,name,arm)] for key in keys]
            raw = p.margins(pred)
            scores[name,arm] = raw*(-1)**polarity
            flips = sum(ok and r["top"]==idx[(*key,name,"clean_Y")]["top"]
                        for key,r,ok in zip(keys,pred,valid,strict=True))
            metrics[name][arm] = dict(aligned=p.info(scores[name,arm],boot),higher_direction=p.info(raw,boot),
                                      flips=flips,eligible=sum(valid))
        assert np.array_equal(-scores[name,"clean_X"],scores[name,"clean_Y"])
    by_query = {a:p.info(scores["higher",a]-scores["lower",a],boot) for a in arms}
    turns = {
        a:int(np.sum((scores["higher",a]>0)&(scores["lower",a]>0)))
        for a in ("clean_X","clean_C","C_mid")
    }
    turns["Y_mid"] = int(np.sum((scores["higher","Y_mid"]<0)&(scores["lower","Y_mid"]<0)))
    passed = all(r[a]["aligned"]["n_positive"] >= 16 for r in metrics.values() for a in ("clean_X","clean_C"))
    passes_effect = passed and all(r["Y_mid"]["aligned"]["ci"][1]<0 and r["C_mid"]["aligned"]["ci"][0]>0
                                   for r in metrics.values())
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(metrics=metrics,query_difference=by_query,both_query_source_correct=turns,
                       baseline_gate=passed,direction_gate=passes_effect,count=len(rows)),f,indent=2)
        f.write("\n")
    for q,v in metrics.items():
        for a,r in v.items():
            print(q,a,round(r["aligned"]["mean"],4),r["aligned"]["ci"],r["flips"],r["eligible"])
    print("gates",passed,passes_effect,"joint with intended signs",turns)


if __name__ == "__main__":
    main()
