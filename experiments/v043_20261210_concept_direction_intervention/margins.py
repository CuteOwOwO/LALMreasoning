"""Per-source paired margin changes from the completed anchor interventions."""
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
V41=next(HERE.parent.glob("v041_*"))


def main():
    queries={q["id"]:q for q in json.loads((V41/"queries.json").read_text())}
    records=list(map(json.loads,(HERE/"records.jsonl").read_text().splitlines()))
    out={}
    for source in ("sound","text","tts"):
        change=[]
        sizes=[]
        for row in (r for r in records if r["mode"]==source):
            dog=row["concept"]=="dog"
            target,original=((2,0) if dog else (0,2))
            margins=[]
            for arm in ("baseline","semantic","random"):
                recog,rules=[],[]
                for key,q in row["answers"][arm].items():
                    logits=q["logits"]
                    if key.startswith("rec"):
                        recog.append(logits[target]-logits[original])
                    else:
                        k=queries[key]["dog"]^dog
                        rules.append(logits[k]-logits[1-k])
                margins.append([np.mean(recog),np.mean(rules)])
            base,sem,rand=np.asarray(margins)
            change.append([sem-base,rand-base,sem-rand])
            sizes.extend(row["amplitudes"][0][1])
        out[source]=dict(mean_delta=np.mean(change,axis=0).tolist(),median_l2=float(np.median(sizes)))
    (HERE/"margins.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":
    main()
