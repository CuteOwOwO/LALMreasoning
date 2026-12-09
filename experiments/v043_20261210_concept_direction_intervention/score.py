import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
V41=next(HERE.parent.glob("v041_*"))


def mean(xs):
    return float(np.mean(xs))


def main():
    path=HERE/"records.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((HERE/"complete.json").read_text())["records_sha"]
    records=list(map(json.loads,path.read_text().splitlines()))
    assert len(records)==36
    qs={q["id"]:q for q in json.loads((V41/"queries.json").read_text())}
    stats={}
    deltas=[]
    for row in records:
        host=row["concept"]
        target=2 if host=="dog" else 0
        old=json.loads((V41/"records"/(row["id"]+".json")).read_text())["answers"]
        for a,scores in row["answers"].items():
            recog=[]
            rules=[]
            for key,q in scores.items():
                logits=q["logits"]
                if a=="baseline":
                    deltas.extend(np.abs(np.array(old[key]["selected"])-q["selected"]).tolist())
                if key.startswith("rec"):
                    recog.append(int(np.argmax(logits)==target))
                else:
                    gold=qs[key]["dog"]^(host=="dog")
                    p=q["selected"][gold]
                    rules.append(1 if p>.5 else .5 if p==.5 else 0)
            stats.setdefault((row["mode"],a),[]).append([all(recog),mean(rules)])
    report={mode:{arm:{"other_recognition":int(sum(x[0] for x in sample)),
                       "other_rule":mean([x[1] for x in sample])}
                  for (m,arm),sample in stats.items() if m==mode}
            for mode in ("sound","text","tts")}
    report["baseline_max_diff"]=max(deltas)
    (HERE/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

if __name__=="__main__":
    main()
