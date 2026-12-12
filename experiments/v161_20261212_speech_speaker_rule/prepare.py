"""Ask about a speaker or word using the same three utterances."""
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MATERIAL = next(HERE.parent.glob("v159_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import AUDIO, LABELS, START, digest, write_manifest


def main():
    source = MATERIAL / "manifest.json"
    data = json.loads(source.read_text())
    blocks = []
    for block in data["blocks"][:20]:
        clips = block["clips"]
        index = block["id"]
        (a, c), (_, b), (_, a_alt) = (item[1] for item in block["pairs"])
        b_alt = b[:-1] + "1"
        sets = [
            ("same_word", (a, b), (a_alt, b_alt)),
            ("word_speaker_conflict", (c, b), (a, a_alt)),
        ]
        jobs = []
        for kind, refs, targets in sets:
            for order, target in itertools.product(range(2), repeat=2):
                ref_a, ref_b = refs[order], refs[1-order]
                references = [ref_a, ref_b]
                recordings = [*references, targets[target]]
                waves = [dict(clips[name], path=str(MATERIAL / clips[name]["path"])) for name in recordings]
                target_clip = clips[targets[target]]
                for task in ("speaker", "word"):
                    if kind == "same_word" and task == "word":
                        continue
                    matches = [int(clips[name][task] == target_clip[task]) for name in references]
                    assert sum(matches) == 1
                    gold = matches.index(1)
                    detail = "said by the same person" if task == "speaker" else "saying the same word"
                    question = f"Which reference is {detail} as the target?"
                    direct = f"{START}Reference A: {AUDIO}\nReference B: {AUDIO}\nTarget: {AUDIO}\n{question} Reply with just A or B.\n"
                    job = dict(kind=kind, task=task, order=order, target=target, labels=LABELS, waves=waves)
                    jobs.append(dict(job, arm="direct", gold=gold, prompt=direct))
                    for inverse in (0, 1):
                        assigned = ["Ben", "Steve"][::(-1 if inverse else 1)]
                        metric = "speaker" if task == "speaker" else "spoken word"
                        # Switch name-to-letter order without moving the audio references.
                        prompt = (
                            f"{START}Reference recording 1: {AUDIO}\nReference recording 2: {AUDIO}\n"
                            f"Assign reference 1 to {assigned[0]} and reference 2 to {assigned[1]}.\n"
                            f"Target: {AUDIO}\nWhich person is assigned to the reference that shares the target's {metric}? "
                            "A: Ben. B: Steve. Reply with just A or B.\n"
                        )
                        jobs.append(dict(job, arm=f"rule_{inverse}", gold=gold ^ inverse, prompt=prompt))
        blocks.append(dict(id=index, jobs=jobs))

    write_manifest(HERE, 1611212, blocks, parent_manifest=digest(source))


if __name__ == "__main__":
    main()
