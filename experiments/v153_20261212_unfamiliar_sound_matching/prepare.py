"""Freeze two-target exact-copy trials before collecting model answers."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from stimuli import AUDIO, LABELS, LENGTH, RATE, START, digest, normalize, save, write_manifest

HERE = Path(__file__).resolve().parent
NATURAL = next(HERE.parent.glob("v081_*")) / "manifest.json"
SEED = 1531212
CONTOURS = (
    ([0, 8, 2, 11], "rises, falls, then rises in pitch"),
    ([10, 3, 8, 0], "falls, rises, then falls in pitch"),
)
TIMBRES = (
    ([1, .13, .05, .04, .02, .02], "smooth, near-sinusoidal tone"),
    ([.58, .68, .42, .31, .23, .17], "bright, buzzy tone"),
)


def synthetic_pair(rng, family):
    t = np.arange(LENGTH) / RATE
    local = ((t - .35) / 4.3).clip(0, 1)
    amplitude = np.sin(np.pi * local) ** 1.2
    base = rng.uniform(160, 330)
    wobble = rng.uniform(.04, .23)
    contour_base, timbre_base = map(int, rng.integers(0, 2, 2))
    waves, descriptions = [], []
    for i in range(2):
        contour = i if family == "contour" else contour_base
        timbre = i if family == "timbre" else timbre_base
        semitones, shape = CONTOURS[contour]
        weights, texture = TIMBRES[timbre]
        freq = base * 2 ** (np.interp(local, [0, .3, .7, 1], semitones) / 12)
        phase = np.cumsum(freq) * 2 * np.pi / RATE
        carrier = sum(w * np.sin(h * phase + h * wobble) for h, w in enumerate(weights, 1))
        waves.append(normalize(amplitude * carrier))
        descriptions.append(f"a {texture} that {shape}")
    return waves, descriptions


def matching_jobs(ref, transforms, kind, details):
    captions = {
        "exact": "",
        "gain": "",
        "neutral": "Note: The reference clips are both included for this comparison.\n",
    }
    if details:
        captions.update(
            common="Note: The reference clips are both short electronic sounds.\n",
            detailed=None,
        )
    jobs = []
    for order in (0, 1):
        for target in (0, 1):
            for arm, cue in captions.items():
                if arm == "detailed":
                    cue = f"Note: A is {details[order]}. B is {details[1-order]}.\n"
                prompt = (
                    f"{START}Reference A: {AUDIO}\nReference B: {AUDIO}\nTarget: {AUDIO}\n"
                    f"{cue}Which reference is the same recording as the target, allowing a volume change? "
                    "Reply with just A or B.\n"
                )
                waves = [ref[order], ref[1-order], (transforms if arm == "gain" else ref)[target]]
                jobs.append(dict(arm=arm, kind=kind, order=order, target=target,
                                 gold=order ^ target, labels=LABELS, waves=waves, prompt=prompt))
    return jobs


def main():
    assert not (HERE / "manifest.json").exists()
    rng = np.random.default_rng(SEED)
    blocks = []
    for index in range(40):
        kind = "contour" if index < 20 else "timbre"
        waves, details = synthetic_pair(rng, kind)
        refs = [save(HERE, f"{index}_{i}", x) for i, x in enumerate(waves)]
        transformed = [save(HERE, f"{index}_{i}_gain", .56 * x) for i, x in enumerate(waves)]
        jobs = matching_jobs(refs, transformed, kind, details)
        for i in range(2):
            prompt = (START + AUDIO + "\nDescribe what you hear in one short sentence. "
                      "Name its source only if you can recognize it.\n")
            jobs.append(dict(arm="free", kind=kind, target=i, waves=[refs[i]], prompt=prompt))
        blocks.append(dict(id=index, details=details, jobs=jobs))

    pools = defaultdict(list)
    used = set()
    for row in json.loads(NATURAL.read_text()):
        if row["source"] not in used:
            pools[row["category"]].append(row)
            used.add(row["source"])
    keys = sorted(pools)
    for key in keys:
        rng.shuffle(pools[key])
    for index in range(40, 80):
        kind = "natural_cross" if index < 64 else "natural_within"
        a, b = rng.choice(keys, 2, replace=False).tolist()
        rows = [pools[a].pop(), pools[b if kind == "natural_cross" else a].pop()]
        refs = [dict(path=r["paths"]["sound"], sha=r["sha"]["sound"]) for r in rows]
        transformed = [dict(item, gain=.56) for item in refs]
        blocks.append(dict(id=index, sources=[r["source"] for r in rows],
                           categories=[r["category"] for r in rows],
                           jobs=matching_jobs(refs, transformed, kind, None)))
    write_manifest(HERE, SEED, blocks, natural_manifest_sha=digest(NATURAL))


if __name__ == "__main__":
    main()
