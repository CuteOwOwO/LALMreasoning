"""Cross-check copy failures with two clips, text, and direct acoustic questions."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v153_*"))
sys.path.insert(0, str(PARENT))
from stimuli import AUDIO, LABELS, START, digest, write_manifest

CHOICES = {
    "contour": ("rises, falls, and rises again", "falls, rises, and falls again"),
    "timbre": ("a smoother, rounded tone", "a brighter, buzzier tone"),
}


def main():
    path = PARENT / "manifest.json"
    parent = json.loads(path.read_text())
    blocks = []
    for index in (0, 1, 2, 20, 21, 22, 40, 41, 42, 64, 65, 66):
        original = parent["blocks"][index]
        jobs = []
        for old in (job for job in original["jobs"] if job["arm"] == "exact"):
            refs = [dict(r, path=str(PARENT / r["path"])) for r in old["waves"]]
            kind, order, target = (old[k] for k in ("kind", "order", "target"))
            gold = old["gold"]
            common = dict(kind=kind, order=order, target=target, labels=LABELS)
            guide = "Reply with just A or B.\n"
            prompt = (
                f"{START}Reference A: {AUDIO}\nReference B: {AUDIO}\nTarget: {AUDIO}\n"
                f"Which reference is an exact copy of the target? {guide}"
            )
            jobs.append(dict(common, arm="three_clips", gold=gold, waves=refs, prompt=prompt))
            prompt = (
                f"{START}First recording: {AUDIO}\nSecond recording: {AUDIO}\n"
                f"Are these recordings exact copies? A: Yes. B: No. {guide}"
            )
            jobs.append(dict(common, arm="two_clips", gold=gold, waves=[refs[0], refs[2]], prompt=prompt))
            words = ("lantern", "garden")
            prompt = (
                f"{START}Reference A: {words[order]}\nReference B: {words[1-order]}\n"
                f"Target: {words[target]}\nWhich reference is an exact copy of the target? {guide}"
            )
            jobs.append(dict(common, arm="text", gold=gold, waves=[], prompt=prompt))
            if kind in CHOICES:
                options = CHOICES[kind]
                question = "How does the pitch contour change?" if kind == "contour" else "Which describes the tone quality?"
                prompt = f"{START}{AUDIO}\n{question} A: {options[order]}. B: {options[1-order]}. {guide}"
                jobs.append(dict(common, arm="acoustic", gold=gold, waves=[refs[2]], prompt=prompt))
        blocks.append(dict(id=len(blocks), parent_block=index, jobs=jobs))
    write_manifest(HERE, 1551212, blocks, parent_manifest=digest(path))


if __name__ == "__main__":
    main()
