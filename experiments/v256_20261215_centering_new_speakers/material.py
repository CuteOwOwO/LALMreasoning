"""Build independent one-speaker quartets from the existing LibriSpeech archives."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import wave

import soundfile as sf

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def eligible(archive, excluded):
    transcripts = {}
    recordings = {}
    with tarfile.open(archive, mode="r|gz") as reader:
        for member in reader:
            path = Path(member.name)
            speaker = path.parts[-3] if len(path.parts) > 3 else ""
            if not speaker.isdigit() or speaker in excluded:
                continue
            if path.name.endswith(".trans.txt"):
                for line in reader.extractfile(member).read().decode().splitlines():
                    name, text = line.split(maxsplit=1)
                    transcripts[name] = text
            elif path.suffix == ".flac" and 12000 <= member.size <= 85000:
                recordings.setdefault(speaker, []).append((member.name, reader.extractfile(member).read()))
    return transcripts, recordings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    out = args.output
    audio = out / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    past = [next(ROOT.parent.glob(ver + "_*")) / "manifest.json" for ver in ("v208", "v209", "v240", "v248")]
    used = {str(r["speaker"]) for file in past for r in json.loads(file.read_text())["items"]}
    metadata = []
    for source in args.archives:
        transcripts, recordings = eligible(source, used)
        for speaker, entries in sorted(recordings.items(), key=lambda pair: int(pair[0])):
            pair = []
            for member, raw in sorted(entries):
                stem = Path(member).stem
                text = transcripts.get(stem, "")
                if not 3 <= len(text.split()) <= 12 or any(r[2] == text for r in pair):
                    continue
                pcm, rate = sf.read(io.BytesIO(raw), dtype="int16")
                if rate != 16000 or pcm.ndim != 1 or not 28000 <= len(pcm) <= 56000:
                    continue
                pair.append((member, pcm, text))
                if len(pair) == 4:
                    break
            if len(pair) != 4:
                continue
            for member, pcm, text in pair:
                filename = audio / (Path(member).stem + ".wav")
                with wave.open(str(filename), "wb") as output:
                    output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    output.writeframes(pcm.astype("<i2").tobytes())
                metadata.append(dict(speaker=speaker, transcript=text, archive=source.name,
                                     member=member, bank={"0": {"wav": [dict(file=filename.name, sha=sha(filename))]}}))
            used.add(speaker)
            if len(metadata) == 64:
                break
        if len(metadata) == 64:
            break
    manifest = dict(archives={f.name: sha(f) for f in args.archives}, material_code=sha(Path(__file__)),
                    excluded_manifests={f.parent.name: sha(f) for f in past}, items=metadata)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(len(metadata) // 4, "speaker quartets", flush=True)


if __name__ == "__main__":
    main()
