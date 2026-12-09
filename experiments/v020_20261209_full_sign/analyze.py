from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("sound","tts")
ARMS = ("identity","negate","random_sign")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    meta = json.loads((HERE/"runtime.json").read_text())
    assert meta["status"]=="completed"
    assert all(digest(p)==s for p,s in meta["hashes"].items())
    assert digest(HERE/"behavior.jsonl")==meta["behavior_sha256"]
    rows = [json.loads(s) for s in (HERE/"behavior.jsonl").read_text().splitlines()]
    assert len(rows)==1620
    results = {}
    for mode in MODES:
        for task in ("recognition","qa"):
            entries = [r for r in rows if r["source"]==mode and r["task"]==task]
            cases = defaultdict(dict)
            for r in entries:
                assert r["condition"] not in cases[r["case"]]
                cases[r["case"]][r["condition"]] = r
                assert r["correct"]==(r["pred"]==r["gold"])
            assert len(cases)==(54 if task=="recognition" else 216)
            assert all(set(c)==set(ARMS) for c in cases.values())
            cell = {}
            for arm in ARMS:
                answers = [c[arm] for c in cases.values()]
                hist = Counter(r["pred"] or "unparsed" for r in answers)
                rescued = harmed = 0
                diffs = defaultdict(lambda:defaultdict(list))
                for c in cases.values():
                    a,b = c["identity"],c[arm]
                    assert a["gold"]==b["gold"]
                    d = int(b["correct"])-int(a["correct"])
                    diffs[a["concept"]][a["pair"]].append(d)
                    rescued += d==1
                    harmed += d==-1
                grouped = []
                for group in diffs.values():
                    assert len(group)==6
                    assert all(len(ds)==(1 if task=="recognition" else 4) for ds in group.values())
                    grouped.append(np.mean([np.mean(ds) for ds in group.values()]))
                assert len(grouped)==9
                boot = np.random.default_rng(meta["seed"]).choice(grouped,(10000,9)).mean(1)
                cell[arm] = dict(correct=sum(r["correct"] for r in answers),n=len(answers),
                    unparsed=hist["unparsed"],predictions=dict(hist),rescued=rescued,harmed=harmed,
                    paired_pp=100*np.mean(grouped),ci_pp=(100*np.quantile(boot,[.025,.975])).tolist(),
                    prior_parity_mismatches=sum(r["baseline_score_equal"] is False for r in answers) if arm=="identity" else None)
            results[mode+"_"+task] = cell
    (HERE/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
    for name,cell in results.items():
        print(name,[(k,c["correct"],c["unparsed"],c["ci_pp"],c["prior_parity_mismatches"]) for k,c in cell.items()])


if __name__=="__main__":
    main()
