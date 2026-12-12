"""Check pair selection inside a tightly recognition-matched audio cohort."""
from itertools import combinations
import json
from pathlib import Path
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent
helper = run_path(str(next(HERE.parent.glob("v133_*/analyze.py"))))
V081, V126 = helper["V081"], helper["V126"]
load, recognition = helper["load"], helper["recognition"]
diagnostic, centered, fit_predict, load_outcomes = (
    helper[k] for k in ("diagnostic","centered","fit_predict","load_outcomes"))


def main():
    _, pooled, _, _ = load_outcomes(True)
    acoustic = json.loads((V081/"acoustic_style_features.json").read_text())
    observed = {}
    for b, items in load(next(HERE.parent.glob("v129_*")), "omni"):
        for e, t in enumerate(b["targets"]):
            observed[t["id"]] = []
            for table in (0, 1):
                selected = [(j, r) for j,r in items if
                            (j["table"], j["event"], j["mode"], j["task"]) == (table, e, "sound","direct")]
                assert len(selected) == 4
                observed[t["id"]].append(np.mean([r["top"].strip().casefold() ==
                    j["labels"][j["gold"]].casefold() for j,r in selected]))
    old = {f.stem: f for f in V081.glob("shard*/*_sound.json")}
    ids, sources, group, concepts, recognized, behavior, low, raw_a, raw_b, name_a, name_b = ([] for _ in range(11))
    for block, items in load(V126, "omni"):
        for e, t in enumerate(block["targets"]):
            k = t["id"]
            recog = recognition(items,e)
            diag, probe = diagnostic(json.loads(old[k+"_sound"].read_bytes()))
            ids.append(k)
            sources.append(t["esc"])
            group.append(block["pair"])
            concepts.append(t["category"])
            recognized.append([*diag, *[recog["sound",q] for q in (0,1)]])
            behavior.append([*probe,min(probe)])
            low.append(acoustic[k+"_sound"][1:5])
            raw_a.append(np.mean(pooled[k,0,"direct"]))
            raw_b.append(np.mean(pooled[k,1,"direct"]))
            name_a.append(observed[k][0])
            name_b.append(observed[k][1])
    variables = [ids,sources,group,concepts,recognized,behavior,low,raw_a,raw_b,name_a,name_b]
    ids,sources,group,concepts,recognized,behavior,low,raw_a,raw_b,name_a,name_b = map(np.asarray,variables)
    p = 1/(1+np.exp(-recognized))
    blocks = [centered(x,concepts) for x in (recognized,low,behavior)]
    train = centered(raw_a,concepts)
    predictions = {"recognition": recognized[:,2:].mean(axis=1),
                   "recognition_and_acoustics":fit_predict(group,train,blocks[:2]),
                   "also_probe":fit_predict(group,train,blocks)}
    matched = []
    for c in np.unique(concepts):
        for i,j in combinations(np.flatnonzero(concepts==c),2):
            if np.min(p[[i,j]]) >= .90 and max(abs(p[i]-p[j])) <= .03:
                matched.append((i,j))
    i,j = np.asarray(matched).T
    result = dict(matched_pairs=len(i), categories=len(set(concepts[i])),
                  pct_sign_different=float(((raw_b[i]>0)!=(raw_b[j]>0)).mean()),
                  max_actual_accuracy_gain_vs_random=float(np.mean(abs(name_b[i]-name_b[j]))/2),
                  predictions={}, dog_examples=[])
    for key,score in predictions.items():
        sign=np.sign(score[i]-score[j])
        observed_sign=np.sign(raw_b[i]-raw_b[j])
        gains=sign*(name_b[i]-name_b[j])/2
        per_pair=[float(gains[group[i]==g].mean()) for g in np.unique(group[i])]
        rng = np.random.default_rng(1401212)
        ci = np.quantile(rng.choice(per_pair,size=(5000,len(per_pair))).mean(axis=1), [.025,.975])
        result["predictions"][key] = dict(ranking=float((1+sign*observed_sign).mean()/2),
                                          observed_name_gain=float(gains.mean()),
                                          per_event_pair=per_pair, macro_ci=ci.tolist())
    for x,y in sorted(matched,key=lambda ij: -abs(predictions["also_probe"][ij[0]]-predictions["also_probe"][ij[1]])):
        if concepts[x] != "dog":
            continue
        if predictions["also_probe"][x] < predictions["also_probe"][y]:
            x,y=y,x
        result["dog_examples"].append({
            "ordered_by_prediction":ids[[x,y]].tolist(),"sources":sources[[x,y]].tolist(),
            "recognition":p[[x,y]].tolist(), "raw_a":raw_a[[x,y]].tolist(),"raw_b":raw_b[[x,y]].tolist(),
            "name_a":name_a[[x,y]].tolist(),"name_b":name_b[[x,y]].tolist()})
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if k!="dog_examples"})
    print(result["dog_examples"][:2])


if __name__ == "__main__":
    main()
