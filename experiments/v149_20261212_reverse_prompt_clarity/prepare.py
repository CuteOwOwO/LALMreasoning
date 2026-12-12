"""Test clearer wording without changing the reverse task or the table."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = next(HERE.parent.glob("v142_*/manifest.json"))
SHIFTS = ("Day", "Night")
SEED = 1491212
PROMPTS = {
    "exclude": "There are exactly two event rows. Exclude the row that describes the target. "
               "Give the name in the {shift} column of the row that remains.",
    "mismatch": "Which person is listed in the {shift} column for the event that the target does not depict? "
                "Exactly one of the two events is absent from the target.",
    "example": "Example: if the two event rows were 'a piano playing' and 'a train passing', and the target "
               "depicted a train passing, use the piano row. Apply this rule to the actual table above. "
               "Use the row that does not match the target. Give the name in that row's {shift} column.",
}


def main():
    raw = SOURCE.read_bytes()
    blocks = []
    for block in json.loads(raw)["blocks"]:
        jobs = []
        for j in block["jobs"]:
            if j["task"] != "reverse" or j["mode"] == "silence":
                continue
            lines = j["prefix"].splitlines()
            position = next(i for i, line in enumerate(lines) if line.startswith("Match the target event"))
            for arm, template in PROMPTS.items():
                new = lines.copy()
                new[position] = template.format(shift=SHIFTS[j["shift"]])
                jobs.append(dict(j, task=arm, prefix="\n".join(new) + "\n"))
        blocks.append(dict(block, jobs=jobs))
    assert len(blocks) == 22 and all(len(b["jobs"]) == 72 for b in blocks)
    with (HERE / "manifest.json").open("x") as f:
        json.dump(dict(seed=SEED, parent=sha256(raw).hexdigest(), blocks=blocks), f, separators=(",", ":"))


if __name__ == "__main__":
    main()
