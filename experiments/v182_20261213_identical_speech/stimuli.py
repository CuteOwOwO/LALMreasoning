import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 1821213
RATE = 16000
SIZE = 24000
TRAIN_WORDS = ("up", "down")
TEST_WORDS = ("left", "right")
VARIANTS = {"ll": (-2.5, .8), "lh": (-2.5, 1.25),
            "hl": (2.5, .8), "hh": (2.5, 1.25)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def path_sha(path):
    return digest(path.read_bytes())


def write(path, record):
    with path.open("x") as handle:
        json.dump(record, handle, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def samples(data):
    with wave.open(io.BytesIO(data)) as reader:
        assert (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) == (1, 2, RATE)
        y = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2") / 32768
    return y


def active(y):
    n = len(y) // 160
    y = y[:n*160]
    rms = (y.reshape(n, 160)**2).mean(axis=1)**.5
    mask = np.flatnonzero(rms > max(.00015, .08*rms.max()))
    if mask.size:
        return y[160*max(0, mask[0]-3):160*(mask[-1]+4)]
    return y[:0]


def median_f0(y):
    values = []
    for i in range(0, len(y)-640+1, 160):
        frame = y[i:i+640].copy()
        frame -= frame.mean()
        if np.std(frame) < .004:
            continue
        corr = np.correlate(frame, frame, "full")[639:]
        lags = np.arange(36, 230)
        strength = corr[lags] / np.sqrt(np.cumsum(frame**2)[639-lags] *
                                       (corr[0]-np.cumsum(frame**2)[lags-1]) + 1e-12)
        peaks = np.flatnonzero((strength[1:-1] > strength[:-2]) &
                               (strength[1:-1] >= strength[2:])) + 1
        if len(peaks):
            strong = peaks[strength[peaks] >= max(.65, .92*strength[peaks].max())]
            if len(strong):
                values.append(RATE / lags[strong[0]])
    return float(np.median(values)) if len(values) >= 4 else None


def render(y, semitones, tempo):
    filter_string = (f"rubberband=tempo={tempo}:pitch={2**(semitones/12):.10f}"
                     ":formant=preserved:pitchq=quality")
    args = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1",
            "-i", "pipe:0", "-af", filter_string, "-f", "f32le", "pipe:1"]
    result = subprocess.run(args, input=y.astype("<f4").tobytes(), capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype="<f4")


def save(directory, stem, y):
    assert 2000 <= len(y) <= SIZE - 1600
    y = y.astype(np.float64)
    y -= y.mean()
    y *= min(.07 / np.sqrt((y*y).mean()), .95 / np.abs(y).max())
    out = np.zeros(SIZE, dtype="<i2")
    out[800:800+len(y)] = np.rint(y*32767).astype("<i2")
    path = directory / f"{stem}.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes(out.tobytes())
    return dict(file=str(path.relative_to(ROOT)), sha=path_sha(path), samples=len(y),
                active_samples=len(active(y)), f0=median_f0(y),
                rms=float(np.sqrt(np.mean((out.astype(float)/32768)**2))))


def prepare(archive):
    dest = ROOT / "audio"
    dest.mkdir()
    counts = dict.fromkeys(TRAIN_WORDS+TEST_WORDS, 0)
    seen = set()
    rows = []
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            parts = member.name.removeprefix("./").split("/")
            if len(parts) != 2 or not parts[1].endswith(".wav") or counts.get(parts[0], 32) >= 32:
                continue
            word, file = parts
            speaker, _ = file.split("_nohash_", 1)
            if speaker in seen:
                continue
            raw = source.extractfile(member).read()
            y = active(samples(raw))
            if not 5200 <= len(y) <= 14500 or median_f0(y) is None:
                continue
            trial = {name: render(y, *settings) for name, settings in VARIANTS.items()}
            if any(not 2000 <= len(v) <= SIZE - 1600 for v in trial.values()):
                continue
            key = f"{word}-{counts[word]:02}"
            clips = {"original": save(dest, f"{key}-original", y)}
            clips.update({k: save(dest, f"{key}-{k}", v) for k, v in trial.items()})
            rows.append(dict(id=key, speaker=speaker, word=word, member=member.name,
                             source_sha=digest(raw), split="train" if word in TRAIN_WORDS else "test",
                             clips=clips))
            seen.add(speaker)
            counts[word] += 1
            if min(counts.values()) == 32:
                break
    assert len(rows) == len(seen) == 128, counts
    info = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    write(ROOT/"manifest.json", dict(seed=SEED, render=info, variants=VARIANTS, data=sorted(rows, key=lambda r:r["id"])))
    print(counts)


if __name__ == "__main__":
    prepare(sys.argv[1])
