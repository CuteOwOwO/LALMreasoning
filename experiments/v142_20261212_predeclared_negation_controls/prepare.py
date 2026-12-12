"""Counterbalance reverse questions with logically equivalent remapped tables."""
from collections import Counter
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = next(HERE.parent.glob("v129_*/manifest.json"))
sys.path.insert(0, str(BASE.parent))
from prepare import AUDIO, START, SHIFTS

SEED = 1421212
TASKS = ("direct", "reverse", "swapped", "conditionals")


def question(op, events, names, row, col, shift, target):
    if op == "conditionals":
        rules = "".join(f"If the target depicts {events[e]}, the answer is {names[2*(1-e)+shift]}.\n"
                        for e in (row,1-row))
    else:
        x = (op == "swapped")
        rules = f"Event | {SHIFTS[col]} | {SHIFTS[1-col]}\n"
        for e in (row,1-row):
            rules += f"{events[e^x]} | {names[2*e+col]} | {names[2*e+1-col]}\n"
        which = "Match the target event to the table." if op != "reverse" else (
            "Match the target event, then use the other event (the one not depicted).")
        rules += f"{which} Give the name listed on the {SHIFTS[shift]} shift.\n"
    return START + rules + f"Target: {target}\nReply with the first name only.\n"


def prepare(b):
    jobs = []
    for row, shift, op in itertools.product(range(2), range(2), TASKS):
        key = next(j for j in b["jobs"] if j["table"] == 1 and j["task"] == "direct"
                   and j["shift"] == shift and j["row_order"] == row)
        col, names = key["col_order"], key["labels"]
        for mode, e in itertools.chain(itertools.product(("text", "tts", "sound"), range(2)), [("silence",0)]):
            t = b["targets"][e]
            wave = [{"path": t["paths"][mode], "sha": t["sha"][mode]}] if mode in ("sound","tts") else []
            target = t["phrase"] if mode == "text" else AUDIO
            jobs.append(dict(mode=mode, task=op, event=e, row_order=row, col_order=col, shift=shift, labels=names,
                             waves=wave, gold=2*(e^(op!="direct"))+shift if mode!="silence" else None,
                             prefix=question(op,b["events"],names,row,col,shift,target)))
    return dict(b,jobs=jobs)


def main():
    raw = BASE.read_bytes()
    counts = Counter()
    blocks = []
    for b in json.loads(raw)["blocks"]:
        counts[b["pair"]] += 1
        if counts[b["pair"]] <= 2:
            blocks.append(prepare(b))
    assert len(blocks) == 22 and all(len(b["jobs"]) == 112 for b in blocks)
    with (HERE/"manifest.json").open("x") as f:
        json.dump(dict(seed=SEED,parent=sha256(raw).hexdigest(),blocks=blocks),f,separators=(",",":"))


if __name__ == "__main__":
    main()
