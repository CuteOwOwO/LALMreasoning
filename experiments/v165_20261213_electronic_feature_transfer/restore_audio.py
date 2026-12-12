"""Recreate ignored PCM assets for v164/v165 in an existing checkout."""
import shutil
import sys
import tempfile
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
DEV = next(HERE.parent.glob("v164_*"))
sys.path.insert(0, str(DEV))
from prepare import render, save
from stimuli import digest


def restore(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    with tempfile.TemporaryDirectory() as stage:
        for block in manifest["blocks"]:
            for side, clip in enumerate(block["clips"]):
                target = directory / clip["path"]
                if target.exists():
                    assert digest(target) == clip["sha"], target
                    continue
                generated = save(Path(stage), target.stem, render(block["feature"], side, *block["params"]))
                assert generated["sha"] == clip["sha"], target
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(Path(stage) / generated["path"], target)


if __name__ == "__main__":
    for directory in (DEV, HERE):
        restore(directory)
