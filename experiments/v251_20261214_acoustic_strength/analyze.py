"""Pair changes in recognition and rule-following by speaker."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
p = next(ROOT.parent.glob("v248_*"))/"analyze.py"
spec = importlib.util.spec_from_file_location("four_way_analysis",p)
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)


def rates(rows,remapped):
    outcomes = defaultdict(dict)
    for r in rows:
        if not remapped or four.balanced(r):
            outcomes[r["speaker"]][(*four.key(r),r["mapping"])] = int(r["top"]==r["correct"])
    return outcomes


def recognition_margin(rows):
    outcome = defaultdict(dict)
    for row in rows:
        truth = four.LETTERS.index(row["correct"])
        logits = row["logits"]
        margin = logits[truth] - max(z for i,z in enumerate(logits) if i!=truth)
        outcome[row["speaker"]][four.key(row)]=margin
    return outcome


def difference(a,b):
    assert a.keys()==b.keys()
    outcomes = {}
    for speaker in a:
        assert a[speaker].keys()==b[speaker].keys()
        outcomes[speaker] = [a[speaker][k]-b[speaker][k] for k in a[speaker]]
    return four.interval(outcomes)


def summary(folder):
    scores = {}
    baseline = None
    for level in ("clean","12","3","-6"):
        direct = four.read(folder/f"{level}-default"/"scores.jsonl")
        rule = four.read(folder/f"{level}-m_first"/"scores.jsonl")
        assert len(direct)==19*8 and len(rule)==len(direct)*10
        current = dict(direct=rates(direct,False), remapped=rates(rule,True), margin=recognition_margin(direct))
        baseline = current if level=="clean" else baseline
        scores[level] = dict(direct_correct=sum(r["top"]==r["correct"] for r in direct),
            direct_n=len(direct), direct_mean_margin=sum(v for values in current["margin"].values()
                                                      for v in values.values())/len(direct),remapped=four.summary(rule),
            difference={k:difference(current[k],baseline[k]) for k in current})
    return scores


if __name__=="__main__":
    print(json.dumps({name:summary(ROOT/name) for name in ("omni","omni7b")},indent=2))
