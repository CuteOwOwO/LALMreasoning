"""Retain the truthful annotations and ask about a single audio input."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SYNTH = next(HERE.parent.glob("v153_*"))
PARENT = next(HERE.parent.glob("v154_*"))
sys.path.insert(0, str(SYNTH))
from stimuli import AUDIO, LABELS, START, digest, write_manifest

NAMES = ("bell-like tones", "dry knocks", "electronic buzzes")
NUMBERS = ("two sounds", "four sounds")


def main():
    path = PARENT / "manifest.json"
    data = json.loads(path.read_text())
    blocks = []
    for b in data["blocks"]:
        if b["id"] % 3 == 2:
            continue
        event, count = b["parts"][2]
        other = b["parts"][1][0]
        jobs = []
        for old in b["jobs"]:
            arm, task, order = (old[k] for k in ("arm", "kind", "order"))
            # Before the reference comparison, the parent contains either the
            # original fixed annotation or the audio placeholders alone.
            prompt = old["prompt"]
            cue = ""
            if "Target note." in prompt:
                cue = "Target note." + prompt.split("Target note.", 1)[1].splitlines()[0] + "\n"
            choices = (NAMES[event], NAMES[other]) if task == "event" else NUMBERS
            gold = (0 if task == "event" else int(count == 4)) ^ order
            first, second = choices[order], choices[1-order]
            question = "What type of sound is in the target?" if task == "event" else "How many sounds occur in the target?"
            waves = []
            content = f"{NUMBERS[int(count == 4)]} of the type called {NAMES[event]}."
            if arm != "text":
                r = old["waves"][2]
                waves = [dict(r, path=str(PARENT / r["path"]))]
                content = AUDIO
            prompt = (
                f"{START}Target: {content}\n{cue}{question} "
                f"A: {first}. B: {second}. Reply with just A or B.\n"
            )
            jobs.append(dict(arm=arm, kind=task, order=order, labels=LABELS, target=int(task == "count"),
                             gold=gold, waves=waves, prompt=prompt))
        blocks.append(dict(id=len(blocks), parent_block=b["id"], jobs=jobs))
    write_manifest(HERE, 1561212, blocks, parent_manifest=digest(path))


if __name__ == "__main__":
    main()
