"""Compare group-level exact-copy effects using independent source-pair resampling."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    groups = {}
    for block in manifest["blocks"]:
        pred = json.loads((HERE / "omni" / f"{block['id']:03}.json").read_text())["rows"]
        assert len(pred) == len(block["jobs"])
        responses = {}
        for job, row in zip(block["jobs"], pred):
            key = job["kind"], job["arm"]
            responses.setdefault(key, []).append(row["top"].strip() == job["labels"][job["gold"]])
        for key, scores in responses.items():
            assert len(scores) == 4
            groups.setdefault(key, []).append(float(np.mean(scores)))

    rng = np.random.default_rng(manifest["seed"])
    intervals = {}
    for arm in ("two_clips", "three_clips"):
        synth = np.array(groups["contour", arm] + groups["timbre", arm])
        intervals[arm] = {}
        for group in ("natural_cross", "natural_within"):
            natural = np.array(groups[group, arm])
            ns = rng.integers(len(natural), size=(10000, len(natural)))
            ss = rng.integers(len(synth), size=(10000, len(synth)))
            delta = natural[ns].mean(axis=1) - synth[ss].mean(axis=1)
            intervals[arm][group] = [float(natural.mean() - synth.mean()),
                                     *np.quantile(delta, [.025, .975]).tolist()]
    print(json.dumps(intervals, indent=2))
    (HERE / "gap_omni.json").write_text(json.dumps(intervals, indent=2) + "\n")


if __name__ == "__main__":
    main()
