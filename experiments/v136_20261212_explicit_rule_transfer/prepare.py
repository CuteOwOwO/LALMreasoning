"""Keep each frozen table and clarify the two alternative operations."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = next(HERE.parent.glob("v129_*/manifest.json"))
SHIFTS = ("Day", "Night")
SEED = 1361212


def update(job):
    op, shift = job["task"], job["shift"]
    if op == "direct":
        return job
    lines = job["prefix"].splitlines()
    if op == "opposite":
        lines[-1] = (
            "First identify the row whose event matches the target. "
            f"Then move to the OTHER row. Give the name in that other row's {SHIFTS[shift]} column."
            " Reply with the first name only."
        )
    else:
        lines = lines[:-2]
        lines.append(
            f"Use the row whose event matches the target. The usual shift is {SHIFTS[1-shift]}. "
            "Today use the opposite shift (Day becomes Night, Night becomes Day). "
            "Give the name on today's shift. Reply with the first name only."
        )
    return dict(job, prefix="\n".join(lines) + "\n")


def main():
    raw = SOURCE.read_bytes()
    count = Counter()
    blocks = []
    for block in json.loads(raw)["blocks"]:
        pair = block["pair"]
        count[pair] += 1
        if count[pair] > 4:
            continue
        blocks.append(dict(block, jobs=[update(j) for j in block["jobs"] if j["table"] == 1]))
    assert len(blocks) == 44
    assert all(len(b["jobs"]) == 60 for b in blocks)
    with (HERE / "manifest.json").open("x") as file:
        json.dump(dict(seed=SEED, parent=sha256(raw).hexdigest(), blocks=blocks), file, separators=(",", ":"))


if __name__ == "__main__":
    main()
