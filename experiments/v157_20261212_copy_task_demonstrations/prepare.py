"""Use examples to make the exact-copy rule explicit before the test."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v155_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import START, digest, write_manifest

DEMOS = (
    "Worked examples of finding the exact copy:\n"
    "Reference A: orange\nReference B: bicycle\nTarget: orange\nAnswer: A\n"
    "Reference A: winter\nReference B: seven\nTarget: seven\nAnswer: B\n"
    "Now do the same comparison for this test.\n"
)


def main():
    path = PARENT / "manifest.json"
    program = json.loads(path.read_text())
    blocks = []
    for old in program["blocks"]:
        if old["id"] % 3 == 2:
            continue
        jobs = []
        for j in old["jobs"]:
            if j["arm"] not in ("text", "three_clips"):
                continue
            jobs.append(j)
            jobs.append(dict(j, arm=j["arm"] + "_demos",
                             prompt=j["prompt"].replace(START, START + DEMOS, 1)))
        blocks.append(dict(id=len(blocks), parent_block=old["parent_block"], jobs=jobs))
    write_manifest(HERE, 1571212, blocks, parent_manifest=digest(path))


if __name__ == "__main__":
    main()
