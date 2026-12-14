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


def main():
    source = next(ROOT.parent.glob("v237_*/analyze.py"))
    spec = importlib.util.spec_from_file_location("qm_analysis", source)
    qm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qm)
    report = {}
    for section, function in (("heads", normalized), ("qm", qm.read)):
        report[section] = {m.name:function(m) for m in sorted((ROOT/section).glob("*"))
                           if len(list((m/"heldout").glob("*.json"))) == 16}
    (ROOT/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
