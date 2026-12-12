"""Verify the frozen copy trials and evaluate the predeclared website gate."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import digest


def main():
    manifest = HERE / "manifest.json"
    sha = digest(manifest)
    runtime = json.loads((HERE/"runtime_omni.json").read_text())
    assert runtime["manifest"] == sha
    results = {"electronic": [], "natural_control": []}
    for block in json.loads(manifest.read_text())["blocks"]:
        saved = json.loads((HERE/"omni"/f"{block['id']:03}.json").read_text())
        jobs, rows = block["jobs"], saved["rows"]
        assert saved["manifest"] == sha and len(jobs) == len(rows) == 6
        correct, ranks, descriptions = [], [], []
        for start in (0, 2):
            score = {}
            for job, row in zip(jobs[start:start+2], rows[start:start+2]):
                gold = job["gold"]
                assert job["waves"][gold] == job["waves"][2]
                assert row["audio_tokens"] > 0 and np.isfinite(row["logits"]).all()
                score[gold] = row["logits"][0] - row["logits"][1]
                correct.append(row["top"].strip() == job["labels"][gold])
            ranks.append(float(score[0] > score[1]) + .5*float(score[0] == score[1]))
        for row in rows[4:]:
            descriptions.append(row["description"].strip())
        results[jobs[0]["kind"]].append(dict(block=block["id"], correct=correct,
            both=[all(correct[:2]), all(correct[2:])], rank=ranks, descriptions=descriptions))
    rng = np.random.default_rng(1621213)
    summaries = {}
    for source, rows in results.items():
        summary = {"blocks": len(rows), "correct": sum(sum(r["correct"]) for r in rows)}
        for key in ("correct", "both", "rank"):
            values = np.array([np.mean(r[key]) for r in rows])
            bootstrap = values[rng.integers(len(rows), size=(10000, len(rows)))].mean(axis=1)
            summary[key+"_rate"] = float(values.mean())
            summary[key+"_interval"] = np.quantile(bootstrap, [.025, .975]).tolist()
        summaries[source] = summary
    e, c = summaries["electronic"], summaries["natural_control"]
    summaries["decision"] = ("control_failed" if c["correct_rate"] <= .75 else "omit_website"
                             if e["correct_rate"] >= .85 and e["both_rate"] >= .75 else "build_website")
    (HERE/"results.json").write_text(json.dumps(dict(summary=summaries, pairs=results), indent=2)+"\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
