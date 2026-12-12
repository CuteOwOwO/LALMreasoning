"""Summarize caption interventions and exact-caption groups."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v122_*"))))
from cohort import load


def signed_margin(logits, event):
    return float(np.logaddexp(*logits[2*event:2*event+2])
                 - np.logaddexp(*logits[2*(1-event):2*(1-event)+2]))


def main():
    arms = defaultdict(list)
    within_prompt = defaultdict(dict)
    captions = defaultdict(set)
    for block, items in load(HERE, "audio"):
        for job, result in items:
            target = block["targets"][job["event"]]
            arm, op, gold = job["arm"], job["task"], job["gold"]
            logits = result["logits"]
            event_margin = signed_margin(logits, gold // 2)
            by_name = result["top"].strip().casefold() == job["labels"][gold].casefold()
            arms[op, arm].append([event_margin > 0, by_name, event_margin])
            group = target["category"], job["description"]
            config = job["row_order"], job["col_order"], job["shift"]
            if arm in ("sound", "neutral", "self_plus_sound", "self_only", "gold"):
                within_prompt[group, op, config, target["source"]][arm] = event_margin
                captions[group].add(target["source"])
    results = {"arms": {f"{op}/{arm}": dict(zip(("row_accuracy", "top_name_accuracy", "row_log_odds"),
                                                np.mean(values, axis=0)), n=len(values))
                       for (op, arm), values in sorted(arms.items())}}
    repeated = {g: sorted(ids) for g, ids in captions.items() if len(ids) >= 2}
    output = defaultdict(list)
    rows = defaultdict(list)
    for (group, op, config, source), amounts in within_prompt.items():
        if group in repeated:
            rows[group, op, config].append(amounts)
    for (group, op, config), amounts in rows.items():
        assert len(amounts) == len(repeated[group])
        for x, y in combinations(amounts, 2):
            for arm, value in x.items():
                output[op, arm, group[0]].append([abs(value-y[arm]), (value>0)!=(y[arm]>0)])
    results["same_caption"] = {"n_groups": len(repeated), "n_sources": sum(map(len, repeated.values())),
                                "matches": {f"{c}/{d}": ids for (c,d),ids in repeated.items()},
                                "outcomes": {}}
    for op, arm in sorted({(op, arm) for op, arm, _ in output}):
        bucket = [obs for (o, a, _), obs in output.items() if (o,a) == (op,arm)]
        results["same_caption"]["outcomes"][f"{op}/{arm}"] = dict(
            mean_abs_delta=float(np.mean([np.mean(obs, axis=0)[0] for obs in bucket])),
            row_disagreement=float(np.mean([np.mean(obs, axis=0)[1] for obs in bucket])),
            n_concepts=len(bucket), n_prompt_pairs=sum(map(len, bucket)))
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results["arms"])
    print(results["same_caption"]["n_sources"], results["same_caption"]["outcomes"])


if __name__ == "__main__":
    main()
