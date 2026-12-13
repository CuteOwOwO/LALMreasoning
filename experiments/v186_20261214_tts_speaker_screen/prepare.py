"""Render fixed-length FLITE trials with crossed voice, order and key mapping."""
from itertools import combinations, product
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import AUDIO, START, LABELS, RATE, save, write_manifest

VOICES = ("slt", "rms", "awb", "kal")
SENTENCES = (
    ("The rain stopped at noon.", "Please close the window."),
    ("The parcel is on the chair.", "We can walk home together."),
    ("The kettle is full of water.", "Take your bag to the station."),
    ("She drew a little circle.", "The train arrived very late."),
    ("The apples are in a bowl.", "Open the book to page ten."),
    ("The garden needs more water.", "He put his coat on the hook."),
    ("The plane flew over the lake.", "We left our boots by the door."),
    ("The clock is five minutes fast.", "She found a key in her pocket."),
    ("The green bus stops here.", "Put a towel on the shelf."),
    ("We will eat after the show.", "A bird sang near the road."),
    ("There is milk in the fridge.", "My shoes are under the table."),
    ("The shop will close at six.", "Please bring the blue folder."),
)
SEED = 1861214
QUESTION = "Are the two recordings spoken by the same voice or by two different voices?"


def render(voice, sentence):
    args = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", f"flite=voice={voice}:text={sentence}", "-ar", str(RATE), "-ac", "1",
            "-f", "f32le", "pipe:1"]
    raw = subprocess.check_output(args)
    y = np.frombuffer(raw, dtype="<f4").astype(float)
    y -= y.mean()
    # Keep the synthesis onset, RMS-normalize and pad to the common input length.
    n = 3 * RATE
    assert RATE//2 <= len(y) <= n-3200
    padded = np.pad(y, (1600, n-1600-len(y)))
    padded *= .04 / np.sqrt(np.mean(padded**2))
    assert abs(padded).max() < .98
    return padded, len(y)


def question(mapping):
    options = ("same voice", "two different voices")[::(-1 if mapping else 1)]
    return (f"{START}Recording 1: {AUDIO}\nRecording 2: {AUDIO}\n{QUESTION}\n"
            f"A: {options[0]}. B: {options[1]}. Reply with A or B only.\n")


def main():
    assert not (HERE/"manifest.json").exists() and not (HERE/"stimuli").exists()
    voice_pairs = [p for p in combinations(VOICES, 2) for _ in range(2)]
    blocks = []
    for i, (voices, texts) in enumerate(zip(voice_pairs, SENTENCES, strict=True)):
        clips = {}
        for speaker, sentence in product(range(2), repeat=2):
            voice = voices[speaker]
            y, n = render(voice, texts[sentence])
            info = save(HERE, f"{i:02d}_{speaker}_{sentence}", y)
            clips[speaker, sentence] = dict(info, voice=voice, sentence=sentence, rendered_samples=n)
        assert len({c["sha"] for c in clips.values()}) == 4
        jobs = []
        for condition in ("cross_sentence", "exact_copy"):
            for s, different, order, mapping in product(range(2), repeat=4):
                pair = [clips[s, 0], clips[s ^ different, int(condition == "cross_sentence")]]
                if order:
                    pair.reverse()
                jobs.append(dict(arm="decision", condition=condition, speaker=s, different=different,
                                 order=order, mapping=mapping, waves=pair,
                                 gold=different ^ mapping, prompt=question(mapping), labels=LABELS))
        blocks.append(dict(id=i, voices=voices, texts=texts, clips=list(clips.values()), jobs=jobs))
    version = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    write_manifest(HERE, SEED, blocks, renderer=version, rate=RATE, samples=3*RATE)


if __name__ == "__main__":
    main()
