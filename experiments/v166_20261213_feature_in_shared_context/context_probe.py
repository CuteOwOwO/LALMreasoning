"""Probe each slot of the same three-audio prefix in a fresh inference."""
import itertools
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v165_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v164_*"))))
from prepare import QUESTIONS, OPTIONS, unpack, write_manifest
from stimuli import digest

SLOTS = ["Reference A", "Reference B", "Target"]


def prepare():
    result = json.loads((PARENT / "results.json").read_text())
    assert result["passed"] >= 16 and result["all"]["raw"]["accuracy"] <= .75
    feature = result["feature"]
    blocks = []
    for b, old in unpack(PARENT):
        jobs = []
        for j in old:
            if j["arm"] != "raw":
                continue
            prefix, question = j["prompt"].rsplit("\n", 2)[:2]
            assert question.startswith("Which reference")
            waves = [dict(w, path=os.path.relpath(PARENT / w["path"], HERE)) for w in j["waves"]]
            sides = [j["order"], 1-j["order"], j["target"]]
            for slot, mapping in itertools.product(range(3), range(2)):
                words = OPTIONS[feature]
                prompt = (f"{prefix}\nFor {SLOTS[slot]} only: {QUESTIONS[feature]}\n"
                          f"A: {words[mapping]}\nB: {words[1-mapping]}\nReply with just A or B.\n")
                jobs.append(dict(arm="slot", slot=slot, mapping=mapping, order=j["order"],
                                 target=j["target"], gold=sides[slot] ^ mapping,
                                 prompt=prompt, waves=waves))
        blocks.append(dict(id=b["id"], jobs=jobs))
    write_manifest(HERE, 1661213, blocks, source_manifest=digest(PARENT / "manifest.json"))


def analyze():
    import numpy as np
    samples = []
    for (b, jobs), (old, prior) in zip(unpack(HERE), unpack(PARENT), strict=True):
        assert b["id"] == old["id"]
        for raw in (j for j in prior if j["arm"] == "raw"):
            rows = [j for j in jobs if (j["order"], j["target"]) == (raw["order"], raw["target"])]
            assert len(rows) == 6
            for mapping in range(2):
                slots = sorted([r for r in rows if r["mapping"] == mapping], key=lambda r: r["slot"])
                a, bmark, x = [r["pred"] ^ mapping for r in slots]
                match = .5 if a == bmark else float(int(x == bmark) == raw["gold"])
                samples.append(dict(pair=b["id"], order=raw["order"], target=raw["target"],
                                    mapping=mapping, slot_ok=[r["ok"] for r in slots],
                                    all_ok=all(r["ok"] for r in slots), recomposed=match, raw=raw["ok"]))
    robust = []
    for i in range(0, len(samples), 2):
        one, two = samples[i:i+2]
        if one["all_ok"] and two["all_ok"]:
            robust.append(one)
    pairs = sorted({j["pair"] for j in samples})
    deltas = np.array([np.mean([j["recomposed"] - j["raw"] for j in samples if j["pair"] == p])
                       for p in pairs])
    bootstrap = np.random.default_rng(1661213).choice(deltas, (20000,len(deltas))).mean(axis=1)
    results = dict(slot_correct=np.sum([j["slot_ok"] for j in samples],axis=0).tolist(),
                   trials=len(samples), all_correct=sum(j["all_ok"] for j in samples),
                   unique_correct=sum(j["recomposed"] == 1 for j in samples),
                   ambiguous=sum(j["recomposed"] == .5 for j in samples),
                   recomposed=np.mean([j["recomposed"] for j in samples]),
                   paired_gain=[deltas.mean(), *np.quantile(bootstrap,[.025,.975])],
                   robust_trials=len(robust), raw_errors_on_robust=sum(1-j["raw"] for j in robust))
    print(results)
    (HERE/"results.json").write_text(json.dumps(dict(**results, samples=samples),indent=2)+"\n")


if __name__ == "__main__":
    {"prepare": prepare, "analyze": analyze}[sys.argv[1]]()
