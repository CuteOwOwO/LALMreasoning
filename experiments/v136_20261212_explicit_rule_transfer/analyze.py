"""Check whether explicit rule wording restores the text ceiling."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load, recognition

V126 = next(HERE.parent.glob("v126_*"))
V129 = next(HERE.parent.glob("v129_*"))
V132 = next(HERE.parent.glob("v132_*"))


def odds(values, event):
    return float(np.logaddexp(*values[2*event:2*event+2])
                 - np.logaddexp(*values[2*(1-event):2*(1-event)+2]))


def main():
    rec = {}
    for block, items in load(V126, "omni"):
        for e in range(2):
            margins = recognition(items, e)
            rec[block["id"], e] = np.mean([margins["sound", r] for r in (0, 1)])
    by_arm = defaultdict(list)
    evidence = defaultdict(list)
    coef = json.loads((V132 / "results.json").read_text())
    old = {b["id"]: iter(items) for b, items in load(V129, "omni")}
    for block, items in load(HERE, "omni"):
        archived = {key(j): r for j, r in old[block["id"]] if j["table"] == 1}
        for style, outputs in (("explicit", {key(j): r for j, r in items}), ("original", archived)):
            for j, _ in items:
                mode, op, gold = j["mode"], j["task"], j["gold"]
                if mode == "silence":
                    continue
                r = outputs[key(j)]
                answer = np.argmax(r["logits"])
                top = r["top"].strip().casefold() == j["labels"][gold].casefold()
                margin = odds(r["logits"], gold // 2)
                by_arm[style, op, mode].append([top, margin > 0, answer % 2 == gold % 2, margin])
                if mode == "sound":
                    quiet_key = key(dict(j, mode="silence", event=0))
                    b = odds(outputs[quiet_key]["logits"], gold // 2)
                    r = rec[block["id"], j["event"]]
                    p = sigmoid(margin)
                    for model in ("silence", "constant", "recognition", "constant_and_recognition"):
                        a, w = coef[model]["folds"][str(block["pair"])]
                        guess = sigmoid(b + a + w*r)
                        evidence[style, op, model].append([(guess-p)**2, (guess>.5)==(p>.5)])
    result = dict(scores={"/".join(key): dict(zip(("name","event","shift","log_odds"), np.mean(v,axis=0)),
                                                n=len(v)) for key,v in by_arm.items()},
                  evidence={"/".join(key): dict(zip(("mse","agreement"), np.mean(v,axis=0)), n=len(v))
                            for key,v in evidence.items()})
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def key(j):
    return tuple(j[k] for k in ("task", "table", "row_order", "col_order", "shift", "mode", "event"))


def sigmoid(x):
    return 1/(1+np.exp(-x))


if __name__ == "__main__":
    main()
