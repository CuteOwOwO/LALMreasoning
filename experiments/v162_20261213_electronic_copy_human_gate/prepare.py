"""Generate unfamiliar electronic motifs with identical note inventories."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
V153 = next(HERE.parent.glob("v153_*"))
V158 = next(HERE.parent.glob("v158_*"))
sys.path.insert(0, str(V153))
from stimuli import AUDIO, LABELS, RATE, START, digest, normalize, save, write_manifest

SEED = 1621213
SCALE = np.array([0, 3, 7, 10, 12, 15])
SHAPES = (
    ([0, 5, 2, 3, 1, 4], [5, 0, 3, 2, 4, 1]),
    ([0, 3, 5, 1, 2, 4], [2, 1, 5, 3, 0, 4]),
    ([4, 0, 5, 1, 3, 2], [4, 5, 0, 3, 1, 2]),
)


def render(notes, base, duration, family):
    time = np.arange(int(6*duration*RATE)) / RATE
    note_pos = time / duration
    hz = base * 2**(np.interp(note_pos, np.arange(6)+.2, notes) / 12)
    pulse = .46 + .54*np.sin(np.pi*(note_pos % 1))**2
    phase = 2*np.pi*np.cumsum(hz)/RATE
    if family == 0:
        tone = np.sin(phase) + .23*np.sin(2*phase)
    elif family == 1:
        tone = np.sin(phase + 1.7*np.sin(2*phase))
    else:
        tone = np.sin(phase) + .38*np.sin(3*phase)*np.sin(2*np.pi*5*time)
    ramp = np.minimum(1., np.minimum(time, time[-1]-time)*32)
    return np.pad(normalize(tone*pulse*ramp)*.48, (2400, 2400))


def build_jobs(clips, condition):
    jobs = []
    for order, target in itertools.product(range(2), repeat=2):
        prompt = (
            f"{START}Reference A: {AUDIO}\nReference B: {AUDIO}\nTarget: {AUDIO}\n"
            "Which reference is an exact copy of the target? Reply with just A or B.\n"
        )
        jobs.append(dict(arm="copy", kind=condition, labels=LABELS, order=order,
                         target=target, gold=order ^ target, prompt=prompt,
                         waves=[clips[order], clips[1-order], clips[target]]))
    for i, clip in enumerate(clips):
        prompt = (f"{START}{AUDIO}\nDescribe this sound in one short sentence. "
                  "Give one distinctive audible feature if you can.\n")
        jobs.append(dict(arm="free", kind=condition, target=i, prompt=prompt, waves=[clip]))
    return jobs


def main():
    assert not (HERE/"manifest.json").exists()
    rng = np.random.default_rng(SEED)
    blocks = []
    for i in range(18):
        family = i//6
        shape = SHAPES[i % len(SHAPES)]
        base = rng.uniform(190, 390)
        duration = rng.uniform(.25, .32)
        clips = [save(HERE, f"{i:02}_{j}", render(SCALE[notes], base, duration, family))
                 for j, notes in enumerate(shape)]
        blocks.append(dict(id=i, family=family, clips=clips,
                           jobs=build_jobs(clips, "electronic")))
    source = V158/"manifest.json"
    controls = [b for b in json.loads(source.read_text())["blocks"]
                if b["jobs"][0]["kind"] == "natural_cross"][:3]
    for block in controls:
        row = next(j for j in block["jobs"] if j["arm"] == "three_clips" and j["order"] == 0)
        clips = row["waves"][:2]
        blocks.append(dict(id=len(blocks), source_block=block["id"], clips=clips,
                           jobs=build_jobs(clips, "natural_control")))
    write_manifest(HERE, SEED, blocks, v158_manifest=digest(source))


if __name__ == "__main__":
    main()
