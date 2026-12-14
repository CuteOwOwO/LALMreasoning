"""Audit performance before running conditional 7B circuit tests."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def main():
    pitch = ROOT/"pitch/predictions.jsonl"
    report = {}
    if pitch.exists():
        rows = [json.loads(line) for line in pitch.read_text().splitlines()]
        values = defaultdict(list)
        top = 0
        for r in rows:
            s = (-1)**(r["order"]+r["mapping"])
            a,b = r["logits"]
            values[r["level"],r["source"]].append((a-b)*s)
            correct = "A" if s*r["level"]>0 else "B"
            top += r["top"]==correct
        assert len(values)==64 and all(len(v)==4 for v in values.values())
        scores = {l:int(sum(np.mean(v)*l>0 for (lev,_),v in values.items() if l==lev)) for l in (-500,500)}
        report["pitch"] = dict(correct=scores, sources_per_direction=32, top=top, top_total=len(rows),
                               gate_passed=min(scores.values())>=22)
    results = sorted((ROOT/"pitch_circuit").glob("*_results.json"))
    if results:
        assert len(results)==32
        errors,strong,actual,prediction=[],[],[],[]
        handoff=defaultdict(list)
        for item in results:
            result=json.loads(item.read_text())
            sealed=json.loads((item.parent/(item.name[:2]+"_seal.json")).read_text())
            keys=lambda row: row["x"]["source"],row["x"]["order"],row["x"]["mapping"],row["q"],row["m"]
            expected={keys(v):v for v in sealed["predictions"]}
            for r in result["joint"]:
                if r["q"] == r["m"]:
                    continue
                pred=expected[keys(r)]
                errors.append(r["d"]-pred["pred"])
                strong.append(r["d"]-pred["stronger"])
                actual.append(r["d"])
                prediction.append(pred["pred"])
            for arm,rows in result["handoff"].items():
                handoff[arm].extend((r["logits"][0]-r["logits"][1])*(-1)**(r["x"]["order"]+r["x"]["mapping"])
                                    for r in rows)
        handoff={k:float(np.mean(v)) for k,v in handoff.items()}
        denominator=handoff["off"]-handoff["relay"]
        report["pitch_circuit"]=dict(gate=report["pitch"]["gate_passed"], handoff=handoff,
            restore_fraction=(handoff["off"]-handoff["restore"])/denominator if denominator else None,
            conflict=len(errors), additive_rmse=rms(errors), single_rmse=rms(strong),
            sign_matches=int(np.sum((np.array(actual)>0)==(np.array(prediction)>0))))
    lexical = ROOT/"lexical"/"summary.json"
    if lexical.exists():
        summary = json.loads(lexical.read_text())["audio"]
        report["lexical_rules"] = {k:{key:v for key,v in row.items() if key!="per_source"}
                                    for k,row in summary.items()}
    circuit = ROOT/"lexical_circuit"
    shards = sorted((circuit/"heldout").glob("*.json"))
    if shards:
        assert len(shards) == 16
        primary = {}
        for arm, direction in (("X",1),("Y",-1)):
            good = 0
            for path in shards:
                rows = [r for r in json.loads(path.read_text())["rows"] if r["arm"]==arm]
                assert len(rows)==4
                good += np.mean([(r["logits"][0]-r["logits"][1])*(-1)**(r["order"]+r["mapping"])
                                 for r in rows])*direction > 0
            primary[arm] = int(good)
        path = next(ROOT.parent.glob("v233_*/analyze.py"))
        spec=importlib.util.spec_from_file_location("handoff_analysis",path)
        analyzer=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(analyzer)
        report["lexical_circuit"] = dict(gate=min(primary.values())>=12, clean=primary,
                                        scored=analyzer.analyze(circuit))
    (ROOT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
