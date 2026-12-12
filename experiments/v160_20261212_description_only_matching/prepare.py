"""Freeze text-only reidentification with a second description of each clip."""
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v159_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import LABELS, START, digest, write_manifest

DEMOS = (
    "Find the reference that most likely describes the same recording as the target.\n"
    "Example 1. A: A barking dog. B: A rain shower. Target: A dog's bark. Answer: A.\n"
    "Example 2. A: Someone coughs. B: A ringing bell. Target: A metal bell rings. Answer: B.\n"
)


def main():
    manifest = PARENT / "manifest.json"
    results = json.loads(manifest.read_text())
    hashes = {}
    blocks = []
    for block in results["blocks"]:
        raw = PARENT / "omni" / f"{block['id']:03}.json"
        saved = json.loads(raw.read_text())
        assert saved["manifest"] == digest(manifest) and len(saved["rows"]) == len(block["jobs"])
        hashes[raw.name] = digest(raw)
        desc = {(job["clip"], job["description_prompt"]): row["description"].strip()
                for job, row in zip(block["jobs"], saved["rows"]) if job["arm"] == "free"}
        jobs = []
        for pair_id, (kind, names) in enumerate(block["pairs"]):
            for order, target, prompt_id in itertools.product((0, 1), repeat=3):
                a, b = (desc[names[i], prompt_id] for i in (order, 1-order))
                for arm in ("cross_description", "identical_description"):
                    index = 1-prompt_id if arm == "cross_description" else prompt_id
                    query = desc[names[target], index]
                    prompt = (
                        f'{START}{DEMOS}Test.\nReference A: "{a}"\nReference B: "{b}"\n'
                        f'Target: "{query}"\nWhich reference most likely describes the same recording '
                        'as the target? Reply with just A or B.\n'
                    )
                    jobs.append(dict(kind=kind, arm=arm, pair_id=pair_id, order=order,
                                     target=target, prompt_id=prompt_id, gold=order ^ target,
                                     labels=LABELS, waves=[], prompt=prompt,
                                     identical_refs=a.casefold() == b.casefold()))
        blocks.append(dict(id=block["id"], jobs=jobs))
    write_manifest(HERE, 1601212, blocks, parent_manifest=digest(manifest), parent_outputs=hashes)


if __name__ == "__main__":
    main()
