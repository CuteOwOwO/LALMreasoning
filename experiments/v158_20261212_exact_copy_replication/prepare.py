"""Apply the two exact-copy prompts to pairs excluded from v155."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v153_*"))
CONTROL = next(HERE.parent.glob("v155_*"))
sys.path.insert(0, str(PARENT))
from stimuli import digest, write_manifest


def main():
    path = PARENT / "manifest.json"
    pilot = CONTROL / "manifest.json"
    original = json.loads(path.read_text())
    controls = json.loads(pilot.read_text())
    excluded = {b["parent_block"] for b in controls["blocks"]}
    templates = {(j["arm"], j["gold"]): j["prompt"]
                 for j in controls["blocks"][0]["jobs"]
                 if j["arm"] in ("two_clips", "three_clips")}
    blocks = []
    for old in original["blocks"]:
        if old["id"] in excluded:
            continue
        jobs = []
        for j in old["jobs"]:
            if j["arm"] != "exact":
                continue
            refs = [dict(r, path=str(PARENT / r["path"])) for r in j["waves"]]
            for arm, waves in (("two_clips", [refs[0], refs[2]]), ("three_clips", refs)):
                jobs.append(dict(j, arm=arm, waves=waves, prompt=templates[arm, j["gold"]]))
        blocks.append(dict(id=len(blocks), parent_block=old["id"], jobs=jobs))
    assert len(blocks) == 68
    write_manifest(HERE, 1581212, blocks, parent_manifest=digest(path), control_manifest=digest(pilot))


if __name__ == "__main__":
    main()
