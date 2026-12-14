"""Aggregate each held-out condition and paired modality differences."""
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v248_*")) / "analyze.py"
spec = importlib.util.spec_from_file_location("pilot_analysis",source)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def paired(path):
    rows = [row for row in pilot.read(path) if pilot.balanced(row)]
    values = defaultdict(dict)
    for row in rows:
        values[(*pilot.key(row),row["mapping"])][row["condition"]] = pilot.score(row)
    if not all(len(v)==2 for v in values.values()):
        return None
    speakers = defaultdict(list)
    for (speaker,*_), outcomes in values.items():
        speakers[speaker].append([a-b for a,b in zip(outcomes["audio"],outcomes["text"],strict=True)])
    return pilot.interval(speakers)


def main():
    paths = sorted(ROOT.glob("*/*/scores.jsonl"))
    reports = pilot.summarize(paths)
    for path in paths:
        measures = reports[str(path.parent)]
        rows = pilot.read(path)
        for condition, report in measures.items():
            subset = [r for r in rows if r["condition"] == condition and pilot.balanced(r)]
            report["out_of_format"] = sum(r["top"] not in pilot.LETTERS or len(r["top"]) != 1 for r in subset)
            report["restricted_accuracy"] = sum(
                (z == z.max())[pilot.LETTERS.index(r["correct"])]/(z == z.max()).sum()
                for r,z in ((r,pilot.np.asarray(r["logits"])) for r in subset)
            ) / len(subset)
        if "audio" in measures and "text" in measures:
            measures["audio_minus_text"] = paired(path)
    print(json.dumps({str(Path(k).relative_to(ROOT)):v for k,v in reports.items()},indent=2))


if __name__ == "__main__":
    main()
