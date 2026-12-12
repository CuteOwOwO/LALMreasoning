"""Reuse question-blind captions and compare three families of textual references."""
import json
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v129_*/manifest.json"))
CAPTIONS = next(HERE.parent.glob("v123_*/captions.json"))
sys.path.insert(0, str(PARENT.parent))
from prepare import AUDIO, START, prompt

SEED = 1301212
ALIAS = {"borrowed": ("apple", "orange"), "novel": ("dax", "wug")}


def main():
    base = PARENT.read_bytes()
    captions = CAPTIONS.read_bytes()
    descriptions = json.loads(captions)["predictions"]
    blocks = []
    for block in json.loads(base)["blocks"]:
        events = block["events"]
        jobs = []
        for job in block["jobs"]:
            if job["mode"] != "sound" or job["table"] != 0 or job["task"] == "compose":
                continue
            event = job["event"]
            target = block["targets"][event]
            if target["source"] not in descriptions:
                continue
            description = descriptions[target["source"]]["phrase"]
            job = dict(job, description=description)
            prefix = job["prefix"]
            for arm, content in {
                "sound": AUDIO,
                "neutral": AUDIO + "\nDescription: An event occurred.",
                "self_plus_sound": AUDIO + "\nDescription: " + description,
                "self_only": "Description: " + description,
                "gold": events[event],
            }.items():
                mode = "sound" if AUDIO in content else "text"
                jobs.append(dict(job, mode=mode, arm=arm, waves=job["waves"] if mode == "sound" else [],
                                 prefix=prefix.replace(AUDIO, content, 1)))
            for family, alias in {"natural": events, **ALIAS}.items():
                keys = alias[::1-2*(block["id"] % 2)] if family != "natural" else alias
                legend = f"The codes for this round are {keys[0]} = {events[0]}; {keys[1]} = {events[1]}.\n"
                for matched in (False, True):
                    text = prompt(keys[event], keys if matched else events, job["labels"],
                                  job["row_order"], job["col_order"], job["task"], job["shift"], 0)
                    text = text.replace(START, START + legend, 1)
                    jobs.append(dict(job, mode="text", waves=[], arm=f"{family}_{'matched' if matched else 'concept'}",
                                     prefix=text))
        if jobs:
            blocks.append(dict(block, jobs=jobs))
    assert sum(len(b["jobs"]) for b in blocks) == 194 * 8 * 11
    with (HERE / "manifest.json").open("x") as f:
        json.dump(dict(seed=SEED, parent=sha256(base).hexdigest(),
                       captions_sha256=sha256(captions).hexdigest(), blocks=blocks), f, separators=(",", ":"))


if __name__ == "__main__":
    main()
