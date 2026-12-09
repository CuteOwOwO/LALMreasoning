"""Audit the complete paired experiment and summarize preregistered contrasts."""
from collections import Counter, defaultdict
import json

import numpy as np

from geometry import CONDITIONS, HERE, MODES, SEED, V6, read_rows, sha


def main():
    runtime = json.loads((HERE / "runtime.json").read_text())
    assert runtime["status"] == "completed"
    assert sha(HERE / "behavior.jsonl") == runtime["behavior_sha256"]
    assert all(sha(p) == digest for p, digest in runtime["hashes"].items())
    manifest = read_rows(V6 / "manifest.jsonl")
    geometry = json.loads((HERE / "geometry.json").read_text())["modes"]
    records = read_rows(HERE / "behavior.jsonl")
    key = lambda r: (r["split"], r["source"], r["task"], r["case"], r["condition"])
    keys = set(map(key, records))
    expected = set()
    for row in manifest:
        split, source, sample = row["split"], row["modality"], row["sample_id"]
        if source not in MODES or split == "train" or not geometry[source]["metrics"]["validation"]["passed"]:
            continue
        if split == "test" and not runtime["recognition"]["validation_"+source]["passed"]:
            continue
        for cond in CONDITIONS:
            expected.add((split, source, "recognition", sample, cond))
            if split == "test":
                expected.update((split,source,"qa",f"{sample}_rot{i}",cond) for i in range(4))
    assert keys == expected and len(keys) == len(records)
    grouped = defaultdict(list)
    for row in records:
        assert row["correct"] == (row["pred"] == row["gold"])
        grouped[key(row)[:3]].append(row)
    summary = {"n":len(records), "sha256":sha(HERE/"behavior.jsonl"), "cells":{}}
    for (split,source,task), rows in grouped.items():
        by = {c:[r for r in rows if r["condition"]==c] for c in CONDITIONS}
        cell = {"counts":{c:dict(n=len(rs),correct=sum(r["correct"] for r in rs),
                         unparsed=sum(r["pred"] is None for r in rs),
                         relative_change_mean=np.mean([r["relative_change"] for r in rs])) for c,rs in by.items()},
                "parity":{name:sum(not r[name] for r in by["identity"])
                          for name in ("baseline_response_equal","baseline_score_equal")}}
        if task == "qa":
            paired = {}
            for c, rs in by.items():
                for r in rs:
                    paired.setdefault(r["case"],{})[c]=r
            for ref in ("identity","sham"):
                diffs = defaultdict(list)
                transitions = Counter()
                for rr in paired.values():
                    a,b = rr[ref], rr["target"]
                    assert a["gold"]==b["gold"]
                    transitions[(a["correct"],b["correct"])] += 1
                    diffs[a["concept"],a["pair"]].append(int(b["correct"])-int(a["correct"]))
                by_class = defaultdict(list)
                for (concept,_), values in diffs.items():
                    assert len(values)==4
                    by_class[concept].append(np.mean(values))
                assert len(by_class)==9 and all(len(v)==6 for v in by_class.values())
                means = np.array([np.mean(by_class[c]) for c in sorted(by_class)])
                draws = np.random.default_rng(SEED).choice(means, size=(10000,9)).mean(1)
                cell["target_minus_"+ref] = dict(pp=100*means.mean(),
                    interval_pp=(100*np.quantile(draws,[.025,.975])).tolist(),
                    rescued=transitions[(False,True)], harmed=transitions[(True,False)])
        summary["cells"]["_".join((split,source,task))]=cell
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
