"""Measure source-specific effects and attention redistribution."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = next(ROOT.parent.glob("v271_*"))
MATERIAL = PARENT
spec = importlib.util.spec_from_file_location("matched_query_analysis", PARENT / "analyze.py")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


def main(model):
    folder = ROOT / model
    rows, keys = shared.load(folder)
    baseline, expected_keys = shared.load(MATERIAL / model)
    assert keys == expected_keys
    signs = np.array([(-1)**(o+m) for _, o, m in keys])
    required = {"X":"X","Y":"Y","all_K_0":"window_K","all_V_0":"window_V","all_KV_0":"route_010"}
    for a, b in required.items():
        assert all(rows[a][k]["logits"] == baseline[b][k]["logits"] and rows[a][k]["top"] == baseline[b][k]["top"] for k in keys)
    eligible = np.array([rows["X"][k]["top"] == ("A" if s > 0 else "B") and
                         rows["Y"][k]["top"] == ("B" if s > 0 else "A") for k,s in zip(keys,signs,strict=True)])
    effect = {name: np.array([(rows["X"][k]["logits"][0]-items[k]["logits"][0])-
                              (rows["X"][k]["logits"][1]-items[k]["logits"][1]) for k in keys])*signs
              for name, items in rows.items()}
    draws = np.random.default_rng(2731215).integers(16,size=(5000,16))

    def curve(a):
        return a.reshape(16,4,*a.shape[1:]).mean(1)[draws].mean(1)

    def stats(a):
        return dict(mean=np.mean(a,axis=0).tolist(), ci=np.quantile(curve(a), [.025,.975],axis=0).tolist())

    effects = {name: dict(effect=stats(x), flips=int(sum(ok and rows[name][key]["top"]==rows["Y"][key]["top"]
                  for key,ok in zip(keys,eligible,strict=True)))) for name,x in effect.items()}
    full_k = effect["all_K_0"]
    both_k = effect["both_K_0"]
    assert np.quantile(curve(full_k), .025) > 0
    mass = {}
    for path in folder.glob("[0-9][0-9].json"):
        for row in json.loads(path.read_text())["attention_mass"]:
            arm = row["arm"]
            group = (row["source"],row["order"],row["mapping"],row["layer"])
            if arm in ("sham","all_K_1","both_K_1","original_K_1","contrary_K_1"):
                mass.setdefault(arm, {})[group] = np.array(row["mass"])
    layers = sorted({group[-1] for group in mass["sham"]})
    comparisons = {}
    for arm, values in mass.items():
        matrix = np.array([[values[(*key, j)] - mass["sham"][(*key, j)] for j in layers] for key in keys])
        comparisons[arm] = stats(matrix)
    output = dict(
        eligible=int(eligible.sum()), baseline_parity=required, conditions=effects,
        joint_K_minus_sum=stats(both_k-effect["original_K_0"]-effect["contrary_K_0"]),
        difference_two_K=stats(effect["contrary_K_0"]-effect["original_K_0"]),
        fraction_candidate_K=dict(mean=float(both_k.mean()/full_k.mean()),
                                  ci=np.quantile(curve(both_k)/curve(full_k),[.025,.975]).tolist()),
        attention_deltas=dict(layers=layers, groups=["original","contrary","rest"], arms=comparisons))
    with (folder/"summary.json").open("x") as file:
        json.dump(output,file,indent=2)
        file.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
