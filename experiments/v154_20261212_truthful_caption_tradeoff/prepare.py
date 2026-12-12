"""Freeze two auditory comparisons on each of the same sound triplets."""
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import AUDIO, LABELS, LENGTH, RATE, START, normalize, save, write_manifest

SEED = 1541212
NAMES = ("bell-like tones", "dry knocks", "electronic buzzes")
NUMBER = {2: "two", 4: "four"}
QUESTIONS = {
    "event": "Which reference has the same kind of sound as the target?",
    "count": "Which reference has the same number of sounds as the target?",
}


def render(rng, event, count):
    audio = np.zeros(LENGTH)
    start = rng.uniform(.45, .90)
    interval = rng.uniform(.72, .90)
    base = rng.uniform(.88, 1.12)
    t = np.arange(int(.35 * RATE)) / RATE
    for i in range(count):
        pitch = base * rng.uniform(.96, 1.04)
        if event == 0:
            hit = np.exp(-13 * t) * sum(
                mag * np.sin(2 * np.pi * hz * pitch * t)
                for mag, hz in [(1, 832), (.51, 1277), (.22, 2071)]
            )
        elif event == 1:
            hit = np.exp(-53 * t) * (
                .55 * rng.normal(size=len(t)) + np.sin(2 * np.pi * 230 * pitch * t)
            )
        else:
            phase = 2 * np.pi * 245 * pitch * t
            hit = np.exp(-7 * t) * np.sin(phase + 1.7 * np.sin(2.4 * phase))
        hit *= np.minimum(1, t * 400) * np.minimum(1, (t[-1] - t) * 200)
        offset = int(RATE * (start + i * interval))
        audio[offset:offset + len(hit)] = hit * rng.uniform(.8, 1.0)
    return normalize(audio) * rng.uniform(.72, 1.0)


def caption(event, count):
    return f"{NUMBER[count]} distinct {NAMES[event]}"


def main():
    assert not (HERE / "manifest.json").exists()
    rng = np.random.default_rng(SEED)
    blocks = []
    for index, (event, other, count, repeat) in enumerate(itertools.product(range(3), (1, 2), (2, 4), range(3))):
        target = event, count
        refs = [(event, 6-count), ((event+other) % 3, count)]
        parts = [*refs, target]
        waves = [save(HERE, f"{index}_{i}", render(rng, *p)) for i, p in enumerate(parts)]
        cues = {
            "direct": "",
            "neutral": "Target note. Sound kind: recorded audio. Occurrence count: left unspecified.\n",
            "event": f"Target note. Sound kind: {NAMES[event]}. Occurrence count: left unspecified.\n",
            "count": f"Target note. Sound kind: recorded audio. Occurrence count: {NUMBER[count]} occurrences.\n",
            "full": f"Target note. Sound kind: {NAMES[event]}. Occurrence count: {NUMBER[count]} occurrences.\n",
            "text": "",
        }
        jobs = []
        for order, (task, question), (arm, cue) in itertools.product(range(2), QUESTIONS.items(), cues.items()):
            indices = [order, 1-order, 2]
            content = [caption(*parts[i]) if arm == "text" else AUDIO for i in indices]
            prefix = f"{START}Reference A: {content[0]}\nReference B: {content[1]}\nTarget: {content[2]}\n"
            jobs.append(dict(
                kind=task, order=order, target=0 if task == "event" else 1, arm=arm, labels=LABELS,
                gold=order ^ (task == "count"),
                waves=[] if arm == "text" else [waves[i] for i in indices],
                prompt=f"{prefix}{cue}{question} Reply with just A or B.\n",
            ))
        blocks.append(dict(id=index, parts=parts, jobs=jobs))
    write_manifest(HERE, SEED, blocks)


if __name__ == "__main__":
    main()
