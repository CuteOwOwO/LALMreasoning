"""Cross the number of rule columns, rule syntax, and target placement."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = next(ROOT.glob("v147_*/manifest.json"))
SEED = 1511212
sys.path.insert(0, str(next(ROOT.glob("v129_*"))))
from prepare import AUDIO, START, SHIFTS


def variants(block, job):
    event_names = [line.split(" | ")[0] for line in job["prefix"].splitlines()
                   if " | " in line and not line.startswith("Event |")]
    assert len(event_names) == 2
    names = job["labels"]
    e, row, col, shift = [job[k] for k in ("event", "row_order", "col_order", "shift")]
    assert job["gold"] == 2*e+shift
    target = AUDIO if job["mode"] == "sound" else block["targets"][e]["phrase"]
    for form, placement in product(("full_table", "single_column", "sentence"), ("target_first", "rules_first")):
        if form == "full_table":
            rule = f"Event | {SHIFTS[col]} | {SHIFTS[1-col]}\n"
            rule += "".join(f"{label} | {names[2*(i^row)+col]} | {names[2*(i^row)+1-col]}\n"
                            for i,label in enumerate(event_names))
        elif form == "single_column":
            rule = f"Event | {SHIFTS[shift]}\n"
            rule += "".join(f"{label} | {names[2*(i^row)+shift]}\n" for i,label in enumerate(event_names))
        else:
            rule = "".join(f"If the target depicts {label}, the {SHIFTS[shift]} handler is {names[2*(i^row)+shift]}.\n"
                           for i,label in enumerate(event_names))
        body = f"Target: {target}\n{rule}" if placement=="target_first" else f"{rule}Target: {target}\n"
        question = f"Who handles the target event on the {SHIFTS[shift]} shift? Reply with the first name only.\n"
        yield dict(job, task=form, placement=placement, prefix=START+body+question)


def main():
    raw = SOURCE.read_bytes()
    count = Counter()
    blocks = []
    for b in json.loads(raw)["blocks"]:
        p = b["pair"]
        count[p] += 1
        if count[p] <= 2:
            blocks.append(dict(b, jobs=[v for j in b["jobs"] if j["task"] == "direct" for v in variants(b,j)]))
    assert len(blocks) == 22 and all(len(b["jobs"]) == 96 for b in blocks)
    with (HERE/"manifest.json").open("x") as f:
        json.dump(dict(seed=SEED, parent=sha256(raw).hexdigest(), blocks=blocks),f,separators=(",",":"))


if __name__ == "__main__":
    main()
