"""Cross competing lexical cues in perceptual recognition, without task rules."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = next(HERE.parent.glob("v129_*/manifest.json"))
PARENT = next(HERE.parent.glob("v126_*/manifest.json"))


def main():
    raw = PARENT.read_bytes()
    v129 = json.loads(SOURCE.read_bytes())
    events = {b["id"]: b["events"] for b in v129["blocks"]}
    blocks = []
    for block in json.loads(raw)["blocks"]:
        names = events[block["id"]]
        jobs = []
        for j in block["jobs"]:
            if j["task"] != "recognition" or j["mode"] != "sound":
                continue
            for arm in ("neutral", "congruent", "conflict"):
                text = "An event was recorded." if arm == "neutral" else "It may be " + names[j["event"] ^ (arm == "conflict")] + "."
                prefix = j["prefix"].replace("Which event does the target depict?",
                                             f"Unverified guess from another listener: {text}\n"
                                             "Listen to the target yourself. Which event does it depict?")
                assert prefix != j["prefix"]
                jobs.append(dict(j, arm=arm, prefix=prefix))
        blocks.append(dict(block, jobs=jobs))
    assert len(blocks) == 110 and all(len(b["jobs"]) == 12 for b in blocks)
    with (HERE / "manifest.json").open("x") as f:
        json.dump(dict(seed=1381212, parent=sha256(raw).hexdigest(), blocks=blocks), f, separators=(",", ":"))


if __name__ == "__main__":
    main()
