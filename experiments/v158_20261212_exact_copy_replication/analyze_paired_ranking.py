"""Measure target-sensitive ranking and leave-one-pair-out threshold calibration."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v153_*"))
SEED = 158


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    captions = json.loads((PARENT / "summary_omni.json").read_text())["descriptions"]
    caption_pairs = {r["block"]: tuple(s.strip().casefold() for s in r["descriptions"])
                     for r in captions}
    groups = defaultdict(list)

    for block in manifest["blocks"]:
        saved = json.loads((HERE / "omni" / f"{block['id']:03}.json").read_text())["rows"]
        assert len(saved) == len(block["jobs"])
        by_arm = defaultdict(dict)
        kind = block["jobs"][0]["kind"]
        for job, result in zip(block["jobs"], saved):
            logits = result["logits"]
            key = job["order"], job["gold"]
            assert key not in by_arm[job["arm"]]
            by_arm[job["arm"]][key] = logits[0] - logits[1]
        for arm, scores in by_arm.items():
            pair = [[scores[order, gold] for gold in (0, 1)] for order in (0, 1)]
            groups[arm, kind].append(pair)
            if kind in ("contour", "timbre"):
                groups[arm, "synthetic"].append(pair)
                a, b = caption_pairs[block["parent_block"]]
                groups[arm, "caption_same" if a == b else "caption_different"].append(pair)

    rng = np.random.default_rng(SEED)
    report = defaultdict(dict)
    for (arm, kind), observations in sorted(groups.items()):
        scores = np.asarray(observations)
        contrasts = scores[:, :, 0] - scores[:, :, 1]
        ranking = ((contrasts > 0) + .5 * (contrasts == 0)).mean(axis=1)
        draws = rng.integers(len(scores), size=(20000, len(scores)))
        interval = np.quantile(ranking[draws].mean(axis=1), [.025, .975]).tolist()
        center = scores.mean(axis=(1, 2))
        held_threshold = (center.sum() - center) / (len(scores) - 1)
        adjusted = scores - held_threshold[:, None, None]
        signed = adjusted * np.array([1, -1])
        report[arm][kind] = dict(
            source_pairs=len(scores),
            ranking=float(ranking.mean()),
            ranking_interval=interval,
            mean_target_contrast=float(contrasts.mean()),
            mean_answer_a_log_odds=float(center.mean()),
            held_source_centered_accuracy=float(np.mean((signed > 0) + .5 * (signed == 0))),
        )
    out = json.dumps(report, indent=2) + "\n"
    (HERE / "paired_ranking_omni.json").write_text(out)
    for arm, groups in report.items():
        for group, values in groups.items():
            print(arm, group, round(values["ranking"]*100, 1),
                  round(values["held_source_centered_accuracy"]*100, 1))


if __name__ == "__main__":
    main()
