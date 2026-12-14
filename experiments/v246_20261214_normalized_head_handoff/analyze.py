"""Compare matched proportions of attention heads and supplemented Q/M regions."""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def normalized(folder):
    paths = sorted((folder/"heldout").glob("*.json"))
    assert len(paths) == 16
    scores = {}
    total = json.loads((folder/"runtime.json").read_text())["total_heads"]
    for i, path in enumerate(paths):
        batch = json.loads(path.read_text())
        assert all(n == 0 for n in batch["checks"])
        for r in batch["rows"]:
            margin = (r["logits"][0]-r["logits"][1])*(-1)**(r["order"]+r["mapping"])
            scores.setdefault(r["arm"], {}).setdefault(i, []).append(margin)
    scores = {k: np.array([np.mean(v[i]) for i in range(16)]) for k,v in scores.items()}
    full = np.mean(scores["none"]-scores["relay"])
    window = np.mean(scores["none"]-scores["window"])
    boot = np.random.default_rng(2461214).integers(16, size=(5000,16))
    out = {}
    for name in sorted(x for x in scores if x.startswith("top_")):
        n = int(name.split("_")[1])
        recovery = scores["none"]-scores[name]
        control = np.mean([v for k,v in scores.items() if k.startswith(f"random_{n}_")], axis=0)-scores[name]
        out[name] = dict(fraction=n/total, full=float(recovery.mean()/full), window=float(recovery.mean()/window),
                         above_random=float(control.mean()), ci=np.quantile(control[boot].mean(axis=1),[.025,.975]).tolist())
    return out


def rule_head_effects():
    folder = ROOT/"rule_heads"/"voxtral"
    source = folder/"predictions.jsonl"
    if not source.exists():
        return None
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    assert len(rows)==1920
    scores = {}
    for r in rows:
        if r["donor_mapping"] is None:
            continue
        k = r["source"], r["candidate_order"], r["mapping"], r["order"], r["donor_mapping"]
        a,b = r["logits"]
        arm = scores.setdefault(r["arm"], {})
        assert k not in arm
        sign = (-1)**(r["candidate_order"] + r["order"] + r["donor_mapping"])
        arm[k] = (a-b)*sign
    values = {}
    for arm, group in scores.items():
        sources=sorted(set(k[0] for k in group))
        assert len(sources)==16 and len(group)==256
        values[arm]=np.array([2*np.mean([v for k,v in group.items() if k[0]==subject]) for subject in sources])
    advantage=values["top4"]-np.mean([v for k,v in values.items() if k.startswith("random")], axis=0)
    boots=np.random.default_rng(2461214).integers(16,size=(5000,16))
    report={k:dict(effect=float(v.mean()), ci=np.quantile(v[boots].mean(axis=1),[.025,.975]).tolist())
            for k,v in values.items()}
    report["top4_above_random"]=dict(effect=float(advantage.mean()),
                                     ci=np.quantile(advantage[boots].mean(axis=1),[.025,.975]).tolist())
    return report


def main():
    source = next(ROOT.parent.glob("v237_*/analyze.py"))
    spec = importlib.util.spec_from_file_location("qm_analysis", source)
    qm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qm)
    report = {}
    for section, function in (("heads", normalized), ("qm", qm.read)):
        report[section] = {m.name:function(m) for m in sorted((ROOT/section).glob("*"))
                           if len(list((m/"heldout").glob("*.json"))) == 16}
    result=rule_head_effects()
    if result is not None:
        report["rule_heads"]=result
    (ROOT/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
