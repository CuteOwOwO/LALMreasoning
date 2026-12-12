"""Freeze new rules shared across sources within each event pair."""
import itertools
import json
import random
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = next(HERE.parent.glob("v121_*/manifest.json"))
SEED = 1291212
START = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
AUDIO = "<|audio_bos|><|AUDIO|><|audio_eos|>"
NAMES = ("Ben", "David", "Kate", "Steve", "Joe", "James", "Tony", "Peter")
SHIFTS = ("Day", "Night")
OPS = ("direct", "opposite", "compose")


def question(op, shift, flip):
    if op == "direct":
        return f"Who handles the target event on the {SHIFTS[shift]} shift?"
    if op == "opposite":
        return f"Who handles the event OTHER THAN the target event on the {SHIFTS[shift]} shift?"
    tags = ("Blue", "Green")[::1 - 2 * flip]
    return (f"Code chart: {tags[0]} means Day. {tags[1]} means Night.\n"
            f"Who handles the target event on the shift identified by code {tags[shift]}?")


def prompt(target, events, names, row_order, col_order, op, shift, flip):
    table = f"Event | {SHIFTS[col_order]} | {SHIFTS[1-col_order]}\n"
    for e in (row_order, 1 - row_order):
        table += f"{events[e]} | {names[2*e+col_order]} | {names[2*e+1-col_order]}\n"
    return (START + f"Target: {target}\nUse the assignment table below.\n" +
            table + question(op, shift, flip) + " Reply with the first name only.\n")


def main():
    contents = BASE.read_bytes()
    blocks = json.loads(contents)["blocks"]
    rng = random.Random(SEED)
    names_by_pair = {p: rng.sample(NAMES, 8) for p in sorted({b["pair"] for b in blocks})}
    output = []
    for block in blocks:
        events = block["jobs"][0]["prefix"].split("\n")[5:7]
        assert events[0].startswith("A: ") and events[1].startswith("B: "), events
        events = [text[3:] for text in events]
        targets = block["targets"]
        jobs = []
        for table, row, shift, op in itertools.product(range(2), range(2), range(2), OPS):
            col = table ^ row ^ shift
            names = names_by_pair[block["pair"]][4*table:4*table+4]
            for mode, e in [("text", 0), ("text", 1), ("sound", 0), ("sound", 1), ("silence", 0)]:
                t = targets[e]
                waves = [{"path": t["paths"]["sound"], "sha": t["sha"]["sound"]}] if mode == "sound" else []
                target = t["phrase"] if mode == "text" else AUDIO
                jobs.append(dict(task=op, event=e, mode=mode, table=table, row_order=row,
                                 col_order=col, shift=shift, labels=names, waves=waves,
                                 gold=2*(e ^ (op == "opposite"))+shift if mode != "silence" else None,
                                 prefix=prompt(target, events, names, row, col, op, shift, table ^ row)))
        output.append(dict(id=block["id"], pair=block["pair"], events=events, targets=targets, jobs=jobs))
    assert len(output) == 110 and all(len(block["jobs"]) == 120 for block in output)
    with (HERE / "manifest.json").open("x") as f:
        json.dump(dict(seed=SEED, parent=sha256(contents).hexdigest(), blocks=output), f, separators=(",", ":"))


if __name__ == "__main__":
    main()
