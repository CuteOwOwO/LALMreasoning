"""Rewrite every cell of the frozen table while keeping the query unchanged."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = next(HERE.parent.glob("v151_*/manifest.json"))
SEED = 1521212


def variants(job):
    lines = job["prefix"].splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("Event | "))
    _, first, second = lines[start].strip().split(" | ")
    rows = [line.strip().split(" | ") for line in lines[start + 1:start + 3]]
    assert len({name for _, a, b in rows for name in (a, b)}) == 4
    assert {name for _, a, b in rows for name in (a, b)} == set(job["labels"])
    grouped = [
        f"If the target depicts {event}, the {first} handler is {a} and the {second} handler is {b}.\n"
        for event, a, b in rows
    ]
    four_rules = [
        f"If the target depicts {event} and the requested shift is {shift}, the answer is {name}.\n"
        for event, a, b in rows
        for shift, name in [(first, a), (second, b)]
    ]
    for name, rules in [("grouped_sentence", grouped), ("four_conditions", four_rules)]:
        yield dict(job, task=name, prefix="".join(lines[:start] + rules + lines[start + 3:]))


def main():
    raw = SOURCE.read_bytes()
    blocks = []
    for block in json.loads(raw)["blocks"]:
        jobs = [v for job in block["jobs"] if job["task"] == "full_table" for v in variants(job)]
        assert len(jobs) == 64
        blocks.append(dict(block, jobs=jobs))
    assert len(blocks) == 22
    with (HERE / "manifest.json").open("x") as out:
        json.dump(dict(seed=SEED, parent=sha256(raw).hexdigest(), blocks=blocks),
                  out, separators=(",", ":"))


if __name__ == "__main__":
    main()
