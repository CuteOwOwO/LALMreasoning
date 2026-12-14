"""Balance playback and label mapping and compare paired model baselines."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OMNI = next(ROOT.parent.glob("v209_*"))


def inspect(path, omni=False):
    grouped = defaultdict(dict)
    report = {}
    for row in map(json.loads, path.read_text().splitlines()):
        level = row["level"]
        if level not in (-500,500):
            continue
        key = row["source"], row["order"], row["mapping"]
        assert key not in grouped[level]
        grouped[level][key] = row
    assert all(len(g)==128 for g in grouped.values()) and len(grouped)==2
    for level, group in sorted(grouped.items()):
        subject = defaultdict(list)
        shift = defaultdict(list)
        exact, lexical, ab = 0,0,0
        for (source,order,mapping), row in group.items():
            sign = (-1)**(order+mapping) * (1 if level>0 else -1)
            score = row["logits"][0]-row["logits"][1]
            pooled = row.get("pooled",row["logits"])
            label = "A" if sign>0 else "B"
            top = row.get("decoded", row["top"])
            top = top.strip()
            subject[source].append(sign*score)
            shift[source].append(sign*(pooled[0]-pooled[1]))
            exact += int(sign*score>0)
            lexical += int(top==label)
            ab += int(top in ("A","B"))
        assert len(subject)==32 and all(len(v)==4 for v in subject.values())
        report[level] = dict(sources_correct=sum(int(np.mean(v)>0) for v in subject.values()),
                             sources=32, mean_signed_margin=float(np.mean(list(subject.values()))),
                             pooled_sources_correct=sum(int(np.mean(v)>0) for v in shift.values()),
                             forced_letter_correct=exact, top_correct=lexical, top_ab=ab, n=len(group))
    return report


def main():
    report = {"omni_reference":inspect(OMNI/"clean.jsonl",omni=True)}
    for model in ("qwen2_audio","voxtral"):
        file = ROOT/model/"predictions.jsonl"
        if file.exists():
            report[model] = inspect(file)
    assert len(report)==3
    with (ROOT/"summary.json").open("x") as out:
        json.dump(report,out,indent=2)
        out.write("\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
