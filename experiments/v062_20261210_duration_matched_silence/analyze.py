"""Substitute a matched silent-audio margin and keep all paired cases and targets fixed."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
V60, V61 = (next(HERE.parent.glob(v+"_*")) for v in ("v060","v061"))
sys.path.insert(0, str(V60))
from score import PAIRS, read, logits, corrected, digest

spec = importlib.util.spec_from_file_location("order_analysis", V61/"analyze.py")
order_analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(order_analysis)


def main():
    parent = read(V61/"summary.json")
    paths = [HERE/"analyze.py", HERE/"protocol.md", V60/"score.py", V61/"analyze.py", V61/"summary.json"]
    all_rows = []
    for g, pair in enumerate(PAIRS):
        directory = HERE/f"shard{g%2}"
        paths += [directory/"complete.json", directory/"runtime.json"]
        completed = read(directory/"complete.json")["hashes"]
        assert len(completed)==48
        for r in parent["rows"]:
            a, k = r["animal"], r["item"]
            if a not in pair:
                continue
            name=f"{a}_{k}_sound.json"
            silent = read(directory/name)
            assert digest(directory/name)==completed[name] and silent["concept"]=="blank"
            new = np.array(r["scores"])
            for i, v in enumerate((V60, V61)):
                d = v/f"shard{g%2}"
                natural = read(d/name)
                assert natural["wave_sha"]==silent["original_wave_sha"] and natural["prefix_tokens"]==silent["prefix_tokens"]
                assert digest(d/name)==read(d/"complete.json")["hashes"][name]
                blank = logits({"answers":{key[2:]:val for key,val in silent["answers"].items() if key.startswith(f"{i}_")}})
                new[i,...,0] = corrected(logits(natural),blank,pair.index(a))[0]
            all_rows.append(dict(animal=a,item=k,gate=r["gate"],matched=r["matched"], scores=new.tolist(),
                                 old_scores=r["scores"], prefix_tokens=silent["prefix_tokens"]))
    chosen = [r for r in all_rows if r["matched"]]
    old = order_analysis.summarize(chosen,"old_scores")
    assert old==parent["matched"]
    now = order_analysis.summarize(chosen,"scores")
    table = np.zeros((3,3),int)
    for r in chosen:
        gate = np.asarray(r["gate"])
        x, y = [np.rint(2*np.array(r[key])[...,0][:,gate]).astype(int) for key in ("old_scores","scores")]
        np.add.at(table, (x.flatten(), y.flatten()), 1)
    d0, d1 = old["balanced"][2], now["balanced"][2]
    report=dict(n=len(chosen), old=old, silence=now, all_silence=order_analysis.summarize(all_rows,"scores"),
                paired_change_counts=table.tolist(), axes=["wrong","tie","correct"],
                reduction=d0-d1, fraction_reduced=1-d1/d0,
                half_explained=bool(d1<=.05 and d1<=.5*d0),
                gap_persists=bool(d1>=.10 and min(v[2] for v in now["balanced_by_style"])>0),
                hashes={str(p.relative_to(HERE.parent)):digest(p) for p in paths}, rows=all_rows)
    assert table.sum()==2*old["observations_per_order"]
    with (HERE/"summary.json").open("x") as f:
        json.dump(report,f,indent=1,allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("rows","hashes")},indent=1))
if __name__=="__main__":
    main()
