"""Evaluate original and alternative positional response defaults."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v248_*"))/"analyze.py"
spec = importlib.util.spec_from_file_location("four_way_analysis",source)
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)


def main():
    reports = {}
    normalized_runs = {}
    for folder in sorted(ROOT.glob("????-????")):
        letters,order = folder.name.split("-")
        rows = four.read(folder/"scores.jsonl")
        assert len(rows)==19*80
        if folder.name=="ABCD-ABCD":
            before = four.read(next(ROOT.parent.glob("v249_*/omni/rephrased/scores.jsonl")))
            assert all(a==b for a,b in zip(rows,before,strict=True))
        new = str.maketrans(letters,"ABCD")
        normalized = [dict(r, top=r["top"].translate(new) if len(r["top"])==1 and r["top"] in letters else "invalid",
                           correct=r["correct"].translate(new),
                           mapping=r["mapping"].translate(new), default=r["default"].translate(new)) for r in rows]
        normalized_runs[folder.name] = normalized
        stats = four.summary(normalized)
        contrast = [r for r in rows if r["default"] != r["correct"]]
        stats["out_of_format"] = sum(len(r["top"])!=1 or r["top"] not in letters for r in contrast)
        stats["ordered_suffix_default"] = sum(r["top"]==order[r["position"]] for r in contrast)
        stats["alphabetical_default"] = sum(r["top"]==letters[r["position"]] for r in contrast)
        stats["all_changed_at_target_n"] = len(contrast)
        reports[folder.name] = stats
    reference = {(*four.key(r),r["mapping"]):r for r in normalized_runs["ABCD-ABCD"]}
    for arm,rows in normalized_runs.items():
        speakers=defaultdict(list)
        for r in rows:
            if four.balanced(r):
                b=reference[(*four.key(r),r["mapping"])]
                speakers[r["speaker"]].append(int(r["top"]==r["correct"])-int(b["top"]==b["correct"]))
        reports[arm]["remapping_change_vs_abcd"]=four.interval(speakers)
    print(json.dumps(reports,indent=2))


if __name__=="__main__":
    main()
