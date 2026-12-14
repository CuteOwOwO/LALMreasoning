"""Pairwise audio response and rule following, clustered by recording pair."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def interval(values, seed=2381214):
    samples = np.asarray(values)
    draw = np.random.default_rng(seed).integers(len(samples), size=(5000, len(samples)))
    return [float(samples.mean()), *np.quantile(samples[draw].mean(axis=1), [.025, .975]).tolist()]


def summarize(rows):
    by_layout = defaultdict(list)
    for row in rows:
        by_layout[row["prompt_order"]].append(row)
    output = {}
    for layout, selected in by_layout.items():
        group = {}
        good = sum(row["top"] == row["correct"] for row in selected)
        result = dict(top_correct=good, total=len(selected), unexpected=sum(
            row["top"] not in ("12" if row["condition"] in {"position", "rule_query"} else "AB")
            for row in selected))
        for row in selected:
            key = row["source"], row["candidate_order"], row["mapping"], row["order"]
            assert key not in group
            group[key] = row
        if selected[0]["condition"] not in {"position", "rule_query"}:
            sources = sorted({r["source"] for r in selected})
            details = {}
            for source in sources:
                effects = []
                pair_both_correct = 0
                for order in (0, 1):
                    def trial(mapping, relative):
                        return group[source, order, mapping, relative ^ order]

                    def margin(mapping, relative):
                        a, b = trial(mapping, relative)["logits"]
                        return a - b

                    effects.append([margin(m, 0) - margin(m, 1) for m in (0, 1)])
                    pair_both_correct += sum(
                        all(trial(m, relative)["top"] == trial(m, relative)["correct"] for m in (0, 1))
                        for relative in (0, 1))
                details[source] = dict(d=effects, both_correct=pair_both_correct)
            effects = np.array([v["d"] for v in details.values()])
            result.update(sources=len(sources),
                          both_orders_follow_rule=int(((effects[:, :, 0] > 0) & (effects[:, :, 1] < 0)).all(axis=1).sum()),
                          both_orders_default_to_first=int((effects > 0).all(axis=(1, 2)).sum()),
                          both_correct=sum(v["both_correct"] for v in details.values()),
                          both_correct_total=4 * len(sources),
                          D_by_candidate_order_and_mapping=effects.mean(axis=0).tolist(),
                          rule_effect=interval(((effects[:, :, 0] - effects[:, :, 1]) / 2).mean(axis=1)),
                          position_effect=interval(effects.mean(axis=(1, 2))),
                          per_source=details)
        else:
            grouped = defaultdict(list)
            for row in selected:
                grouped[row["source"]].append(row["top"] == row["correct"])
            result["accuracy_interval"] = interval([np.mean(v) for v in grouped.values()])
        output[layout] = result
    return output


def check_v236(rows):
    result = {}
    root = next(Path(__file__).resolve().parent.parent.glob("v236_*"))
    for layout in ("q_first", "m_first"):
        old = [r for r in load(root / layout / "voxtral/clean.jsonl") if r["world"] == "X"]
        new = {(r["source"], r["order"], r["mapping"]): r for r in rows
               if r["prompt_order"] == layout and r["candidate_order"] == 0}
        differences = []
        identical_top = 0
        for r in old:
            other = new[(r["source"], r["order"], r["mapping"])]
            differences.extend(abs(a - b) for a, b in zip(r["logits"], other["logits"], strict=True))
            identical_top += other["top"] == r["top"]
        result[layout] = dict(top_match=identical_top, total=len(old), max_abs_logit_error=max(differences))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check-v236", action="store_true")
    args = parser.parse_args()
    result = {f.stem: summarize(load(f)) for f in sorted(args.folder.glob("*.jsonl"))}
    if args.check_v236:
        result["v236"] = check_v236(load(args.folder / "audio.jsonl"))
    (args.folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, summary in result.items():
        for layout, row in summary.items():
            print(name, layout, json.dumps({k: v for k, v in row.items() if k != "per_source"}))
