"""Build fixed matched lexical inputs from the original test-other PCM."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import wave

import numpy as np
import soundfile

ROOT = Path(__file__).resolve().parent


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main(archive):
    pitch = next(ROOT.parent.glob("v268_*")) / "manifest.json"
    reference = json.loads(pitch.read_text())
    archive_hash = file_hash(archive)
    assert archive_hash == reference["archive_sha"]
    source_manifest = next(ROOT.parent.glob("v209_*")) / "manifest.json"
    older = {x["speaker"] for x in json.loads(source_manifest.read_text())["items"]}
    assert older.isdisjoint(x["speaker"] for x in reference["items"])
    output = ROOT / "audio"
    output.mkdir(exist_ok=True)
    records = []
    with tarfile.open(archive, "r:gz") as tar:
        for old in reference["items"]:
            member = old["archive_member"]
            raw = tar.extractfile(member).read()
            assert digest(raw) == old["origin_sha"]
            pcm, sample_rate = soundfile.read(io.BytesIO(raw), dtype="int16")
            assert sample_rate == 16000 and pcm.ndim == 1 and 0 < len(pcm) <= 54400
            padded = np.pad(pcm, (1600, 54400-len(pcm))).astype("<i2")
            assert np.array_equal(padded[1600:1600+len(pcm)], pcm)
            path = output / f"{old['source']}.wav"
            with wave.open(str(path), "wb") as writer:
                writer.setparams((1, 2, 16000, len(padded), "NONE", "not compressed"))
                writer.writeframes(padded.tobytes())
            fields = {k: old[k] for k in ("speaker", "source", "transcript", "origin_sha", "archive_member")}
            records.append(dict(fields, n_samples=len(pcm),
                bank={"0": {"wav": [{"file": path.name, "sha": file_hash(path)}]}}))
    assert len(records) == 32 and len({x["speaker"] for x in records}) == 32
    assert all(a["transcript"] != b["transcript"] for a, b in zip(records[::2], records[1::2], strict=True))
    with (ROOT / "manifest.json").open("x") as file:
        json.dump(dict(archive=archive.name, archive_sha=archive_hash, source_manifest_sha=file_hash(pitch),
                       code_sha=file_hash(Path(__file__)), soundfile=soundfile.__version__, items=records),
                  file, indent=2)
        file.write("\n")
    print(len(records), "recordings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    main(parser.parse_args().archive)
