"""Tighten the causal assumptions and add a withheld-witness arm."""
import itertools
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = next(HERE.parent.glob("v174_*"))
sys.path.insert(0, str(PREVIOUS))
import run as original

original.HERE = HERE
SEED = 1751213
CLAUSE = (
    "During the test, switching off A's device leaves any separate device powered. "
    "B's message plays if and only if B's own device has power. Playback cannot fail for any other reason.\n"
)


def prepare():
    old = PREVIOUS/"manifest.json"
    blocks = json.loads(old.read_text())["blocks"]
    for block in blocks:
        for job in block["jobs"]:
            for ref in job["waves"]:
                ref["path"] = os.path.relpath(PREVIOUS/ref["path"],HERE)
            if job["arm"]=="transfer":
                job["prompt"] = job["prompt"].replace(original.RULE,original.RULE+CLAUSE,1)
        for j in tuple(block["jobs"]):
            if j.get("carrier") == "words" and j["shared"] == 0:
                prompt = j["prompt"].replace(original.OBS[0],"The observation is unavailable.",1)
                block["jobs"].append(dict(j,arm="hidden_witness",carrier="hidden",prompt=prompt))
    original.write_manifest(HERE,SEED,blocks,v174_manifest=original.digest(old))


def analyze():
    original.analyze()
    data = original.unpack(HERE)
    read, choices = {}, {}
    for shared in range(2):
        g = [r for b,rows in data for r in rows if r["arm"]=="read" and r["shared"]==shared]
        read[str(shared)] = [sum(r["ok"] for r in g),len(g)]
    for scope in range(2):
        g = [r for b,rows in data for r in rows if r["arm"]=="hidden_witness" and r["scope"]==scope]
        choices[str(scope)] = [sum(r["pred"] != r["gold"] for r in g),len(g)]
    held = dict(read_correct_by_silent=read,without_witness_change_choice_by_scope=choices)
    (HERE/"diagnostics.json").write_text(json.dumps(held,indent=2)+"\n")
    print(held)


if __name__ == "__main__":
    {"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
