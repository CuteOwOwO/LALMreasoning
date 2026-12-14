"""Score changes in the recipient model's native output."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
SEED=2591215


def outcome(row):
    z=np.asarray(row["logits"])
    correct="ABCD".index(row["correct"])
    default="ABCD".index(row["default"])
    wrong="ABCD".index(row["wrong_rule"][row["position"]])
    ranks=z==z.max()
    return [row["top"]==row["correct"],ranks[correct]/sum(ranks),
            row["top"] in "WXYZ" and len(row["top"])==1,
            z[correct]-z[default],z[wrong]-z[correct],ranks[wrong]/sum(ranks)]


def summarize(payload):
    by_speaker=defaultdict(list)
    for row in payload:
        by_speaker[row["speaker"]].append(outcome(row))
    averages=np.asarray([np.mean(m,axis=0) for m in by_speaker.values()])
    rng=np.random.default_rng(SEED)
    repeated=averages[rng.integers(len(averages),size=(5000,len(averages)))].mean(axis=1)
    return dict(n=len(payload),top_correct=sum(r["top"]==r["correct"] for r in payload),
                mean=averages.mean(axis=0).tolist(),ci=np.quantile(repeated,[.025,.975],axis=0).T.tolist())


def score(path):
    data=defaultdict(list)
    for line in path.open():
        row=json.loads(line)
        if row["arm"]!="zero":
            data[row["arm"]].append(row)
    outputs={}
    native=[r for r in data["native"] if r["mapping"]!="ABCD"]
    assert len(native)==480
    for arm,rows in data.items():
        changed=[r for r in rows if r["mapping"]!="ABCD"]
        comparison=defaultdict(list)
        for a,b in zip(changed,native,strict=True):
            assert (a["clip"],a["reversed"],a["mapping"])==(b["clip"],b["reversed"],b["mapping"])
            comparison[a["speaker"]].append(np.array(outcome(a),float)-np.array(outcome(b),float))
        per_speaker=np.array([np.mean(q,axis=0) for q in comparison.values()])
        sampled=np.random.default_rng(SEED).integers(len(per_speaker),size=(5000,len(per_speaker)))
        outputs[arm]=dict(remapped=summarize(changed),identity=summarize([r for r in rows if r["mapping"]=="ABCD"]),
                          paired_change=per_speaker.mean(0).tolist(),
                          change_ci=np.quantile(per_speaker[sampled].mean(1),[.025,.975],axis=0).T.tolist())
    return outputs


if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"scores.jsonl"
    print(json.dumps(score(path),indent=2))
