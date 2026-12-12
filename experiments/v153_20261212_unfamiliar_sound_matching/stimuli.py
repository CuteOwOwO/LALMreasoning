"""Render reusable PCM stimuli and preserve the waveform hashes."""
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

RATE = 16000
LENGTH = 5 * RATE
LABELS = ["A", "B"]
START = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
AUDIO = "<|audio_bos|><|AUDIO|><|audio_eos|>"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def save(directory, name, audio):
    path = directory / "stimuli" / f"{name}.wav"
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, LENGTH, "NONE", "not compressed"))
        out.writeframes(np.round(audio * 32767).clip(-32768, 32767).astype("<i2").tobytes())
    return dict(path=str(path.relative_to(directory)), sha=digest(path))


def normalize(audio):
    return 0.74 * audio / np.abs(audio).max()


def write_manifest(directory, seed, blocks, **extra):
    path = directory / "manifest.json"
    assert not path.exists(), path
    path.write_text(json.dumps(dict(seed=seed, numpy=np.__version__, blocks=blocks, **extra)) + "\n")
    print(path, digest(path), sum(len(b["jobs"]) for b in blocks), "jobs")
