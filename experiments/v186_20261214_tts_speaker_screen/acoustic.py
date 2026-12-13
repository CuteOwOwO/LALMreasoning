"""Check pure duration and spectrum distances on the same cross-sentence pairs."""
import json
from pathlib import Path
import wave

import numpy as np

HERE = Path(__file__).resolve().parent


def feature(path):
    with wave.open(str(path), "rb") as source:
        y = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2") / 32768
    frames = np.lib.stride_tricks.sliding_window_view(y, 512)[::160]
    energy = np.sqrt(np.mean(frames**2, axis=1))
    active = frames[energy > max(.005, .08*energy.max())]
    powers = np.abs(np.fft.rfft(active*np.hanning(512)))**2
    # Coarse log spectrum. Remove average log level from each frame.
    bounds = np.unique(np.geomspace(3, 150, 24).astype(int))
    bands = np.array([powers[:, lo:hi].mean(1) for lo, hi in zip(bounds[:-1], bounds[1:])]).T
    log_bands = np.log(bands + 1e-5)
    log_bands -= log_bands.mean(1, keepdims=True)
    return np.mean(log_bands, axis=0), len(active)


def main():
    report = {"spectrum": [], "active_duration": []}
    for block in json.loads((HERE/"manifest.json").read_text())["blocks"]:
        features = {(c["voice"], c["sentence"]): feature(HERE/c["path"]) for c in block["clips"]}
        for voice, other in (block["voices"], block["voices"][::-1]):
            a = features[voice, 0]
            same = features[voice, 1]
            different = features[other, 1]
            for index, key in enumerate(report):
                close = np.linalg.norm(a[index]-same[index])
                far = np.linalg.norm(a[index]-different[index])
                report[key].append(int(np.sign(far-close)))
    print(json.dumps({k: dict(higher=v.count(1), lower=v.count(-1), ties=v.count(0))
                      for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
