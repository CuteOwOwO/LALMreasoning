"""Summarize causal head interventions and diagnostic layer scores."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
pilot = next(ROOT.parent.glob("v248_*"))
spec = importlib.util.spec_from_file_location("four_way_analysis",pilot/"analyze.py")
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)


def summarize(layout,reference_name):
    data = defaultdict(list)
    for row in map(json.loads,(ROOT/("omni-"+layout)/"scores.jsonl").read_text().splitlines()):
        data[row["arm"]].append(row)
    holdout = next(ROOT.parent.glob(f"v249_*/omni/{reference_name}/scores.jsonl"))
    reference = {(*four.key(r),r["mapping"]):r for r in four.read(holdout) if r["condition"]=="audio"}
    native = data["native"]
    assert len(native)==640
    max_error = 0.
    for r in native:
        old = reference[(*four.key(r),r["mapping"])]
        assert r["top"]==old["top"]
        max_error = max(max_error,*[abs(a-b) for a,b in zip(r["logits"],old["logits"],strict=True)])
    assert max_error == 0.
    by_arm = {arm:four.summary(rows) for arm,rows in data.items()}
    random = [data["random"+str(i)] for i in range(4)]
    effect = defaultdict(list)
    for r,*controls in zip(data["top4"],*random,strict=True):
        if four.balanced(r):
            assert all(four.key(c)==four.key(r) and c["mapping"]==r["mapping"] for c in controls)
            effect[r["speaker"]].append([four.score(r)[0]-np.mean([four.score(c)[0] for c in controls]),
                int(r["top"]==r["correct"])-np.mean([c["top"]==c["correct"] for c in controls])])
    def margin(row):
        logits=row["logits"]
        return logits[four.LETTERS.index(row["correct"])]-logits[four.LETTERS.index(row["default"])]
    target_vs_default={}
    for arm,rows in data.items():
        changes=defaultdict(list)
        for a,b in zip(rows,native,strict=True):
            assert four.key(a)==four.key(b) and a["mapping"]==b["mapping"]
            if four.balanced(a):
                changes[a["speaker"]].append(margin(a)-margin(b))
        target_vs_default[arm]=four.interval(changes)
    layer = {}
    for i in range(len(native[0]["lens"])):
        groups = defaultdict(list)
        for row in native:
            if four.balanced(row):
                probe = dict(row,logits=row["lens"][i])
                groups[row["speaker"]].append(four.score(probe))
        layer[str(i)] = four.interval(groups)
    return dict(max_baseline_error=max_error, arms=by_arm,
        top4_minus_random=four.interval(effect),layer=layer, target_vs_default_shift=target_vs_default)


if __name__=="__main__":
    print(json.dumps({name:summarize(name,reference) for name,reference in
                      (("m_first","rule-first"),("paraphrase","rephrased"))},indent=2))
