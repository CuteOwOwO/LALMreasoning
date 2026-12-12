"""Find how much of the clip ordering transfers to a second frozen model."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v131_*"))))
from analyze import V126, load_outcomes, compare, pair_indices
from cohort import load, recognition

V121 = next(HERE.parent.glob("v121_*"))


def event_odds(logits, gold):
    return float(np.logaddexp(*logits[2*gold:2*gold+2]) -
                 np.logaddexp(*logits[2*(1-gold):2*(1-gold)+2]))


def read(path, model):
    evidence = {}
    for b, items in load(path, model):
        def config(j):
            return j["row_order"], j["col_order"], j["shift"]
        quiet = {config(j):r for j,r in items if j["mode"] == "silence"}
        votes = defaultdict(list)
        for j, r in items:
            if j["task"] != "shift" or j["mode"] not in ("sound","text"):
                continue
            event = j["event"]
            votes[event, j["mode"]].append(
                event_odds(r["logits"], event) - event_odds(quiet[config(j)]["logits"], event))
        for e, t in enumerate(b["targets"]):
            rec = recognition(items,e)
            evidence[t["id"]] = dict(pair=b["pair"], concept=t["category"],
                 sound=np.mean(votes[e,"sound"]), text=np.mean(votes[e,"text"]),
                 recognition=np.mean([rec["sound", i] for i in (0,1)]),
                 high=min(rec["sound", i] for i in (0,1)) >= np.log(9))
    return evidence


def main():
    audio = read(V121, None)
    omni = read(V126, "omni")
    _, new, rescue, _ = load_outcomes(True)
    ids = sorted(omni)
    concepts = np.asarray([omni[k]["concept"] for k in ids])
    pairs = np.asarray([omni[k]["pair"] for k in ids])
    high = np.asarray([omni[k]["high"] and audio[k]["high"] for k in ids])
    results = {"n_sources":len(ids),"n_high_both":int(high.sum()),"scores":{}}
    new_rescue = np.asarray([np.mean(q) if (q := rescue[k,1,"direct"]) else np.nan for k in ids])
    i,j = pair_indices(concepts)
    m = high[i]&high[j]
    for source, predictions, target, outcome, r in (
        ("7B", audio, "Omni_v126", np.asarray([omni[k]["sound"] for k in ids]), np.full(len(ids), np.nan)),
        ("7B", audio, "Omni_new_table", np.asarray([np.mean(new[k,1,"direct"]) for k in ids]), new_rescue),
        ("Omni", omni, "Omni_new_table", np.asarray([np.mean(new[k,1,"direct"]) for k in ids]), new_rescue),
    ):
        for metric in ("sound", "text", "recognition"):
            pick = np.asarray([predictions[k][metric] for k in ids])
            results["scores"][f"{source}/{metric}/{target}"] = {
                "all":compare(pick,outcome,r,i,j,pairs),
                "high":compare(pick,outcome,r,i[m],j[m],pairs)}
    (HERE/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print({k: [round(x["pairwise"],3) for x in v.values()] for k,v in results["scores"].items()})


if __name__ == "__main__":
    main()
