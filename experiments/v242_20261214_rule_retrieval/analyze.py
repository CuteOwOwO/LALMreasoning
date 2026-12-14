"""Report rule retrieval and its overlap with incorrect mapped answers."""
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def identity(row):
    return row["source"], row["candidate_order"], row["order"]


def key(row):
    return *identity(row), row["mapping"], row["prompt_order"]


def main():
    position = {identity(r): r["top"] == r["correct"]
                for r in load(next(ROOT.parent.glob("v239_*/voxtral/position.jsonl")))}
    mapped = {f.stem: {key(r): r for r in load(f)} for f in (ROOT/"voxtral").glob("*.jsonl")}
    main_trials = load(next(ROOT.parent.glob("v238_*/voxtral/audio.jsonl")))
    summary = {}
    for order in ("q_first", "m_first"):
        main = [r for r in main_trials if r["prompt_order"] == order]
        report = {}
        for name, table in mapped.items():
            score = [table[key(r)] for r in main]
            report[name] = dict(correct=sum(r["top"] == r["correct"] for r in score),
                                total=len(score), top=dict(Counter(str(r["top"]) for r in score)))
        eligible = [r for r in main if position[identity(r)] and all(a[key(r)]["top"] == a[key(r)]["correct"]
                                                                   for a in mapped.values())]
        report["both_rule_queries_and_recognition_correct"] = len(eligible)
        report["still_wrong_original_answer"] = sum(r["top"] != r["correct"] for r in eligible)
        summary[order] = report
    (ROOT/"voxtral/summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
