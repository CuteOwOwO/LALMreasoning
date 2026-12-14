"""Build pitch worlds from held-out LibriSpeech short utterances."""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile
import wave

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
parent = next(ROOT.parent.glob("v182_*/stimuli.py"))
spec = importlib.util.spec_from_file_location("v182_audio_support",parent)
v182 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v182)
RATE, LENGTH = 16000, 56000
TWO_TEMPOS = (0.99, 1.01)


def checksum(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def candidates(archive):
    lines, groups = {}, {}
    for m in archive:
        p = Path(m.name)
        if p.suffix == ".flac":
            groups.setdefault(p.parts[-3], []).append(m)
        elif p.name.endswith(".trans.txt"):
            for line in archive.extractfile(m).read().decode().splitlines():
                name, text = line.split(maxsplit=1)
                lines[name] = text
    return groups, lines


def raw_versions(body, units):
    versions, pitches = {}, {}
    for level in units:
        current = []
        for pos,tempo in enumerate(TWO_TEMPOS):
            y = v182.render(body, (level * (1 if pos==0 else -1))/200., tempo)
            if not 14000 <= len(y) <= LENGTH-3200:
                return None
            y = np.pad(y.astype(np.float64), (1600, LENGTH-1600-len(y)))
            y -= y.mean()
            y *= .038 / np.sqrt(np.mean(y*y))
            if abs(y).max() >= .98:
                return None
            current.append(y)
        f = [v182.median_f0(y) for y in current]
        if not all(a is not None for a in f):
            return None
        gap = 1200*np.log2(f[0]/f[1])
        if abs(gap-level) > (80 if level==0 else 120):
            return None
        pitches[str(level)] = dict(f0=f,cents=float(gap))
        versions[str(level)] = current
    return versions, pitches


def save(path, y):
    with wave.open(str(path), "wb") as f:
        f.setparams((1,2,RATE,0,"NONE","not compressed"))
        f.writeframes(np.rint(y*32767).astype("<i2").tobytes())
    return dict(file=str(path.name),sha=checksum(path))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--n",type=int,default=12)
    ap.add_argument("--levels",nargs="+",type=int,default=[-500,0,500])
    args=ap.parse_args()
    root=args.root
    assert sorted(set(args.levels))==args.levels and args.levels==[-x for x in args.levels[::-1]]
    audio=root/"audio"
    audio.mkdir()
    kept=[]
    with tarfile.open(args.archive) as a:
        groups, trans = candidates(a)
        for speaker, members in sorted(groups.items(),key=lambda kv:int(kv[0])):
            selected=False
            for m in sorted(members,key=lambda z:z.name):
                # Avoid decoding long excerpts. A compact complete utterance is enough.
                if m.size < 14000 or m.size > 80000:
                    continue
                stem=Path(m.name).stem
                if not 3<=len(trans.get(stem,"").split())<=12:
                    continue
                raw=a.extractfile(m).read()
                y,rate=sf.read(io.BytesIO(raw),dtype="float64")
                assert rate==RATE and y.ndim==1
                if not 28000<=len(y)<=51000:
                    continue
                item=raw_versions(y,args.levels)
                if item is None:
                    continue
                versions,pitches=item
                for level,arrs in versions.items():
                    pitches[level]["wav"]=[save(audio/f"{stem}_{level}_{i}.wav",y) for i,y in enumerate(arrs)]
                kept.append(dict(source=stem,speaker=speaker,transcript=trans[stem],archive_member=m.name,
                                 origin_sha=hashlib.sha256(raw).hexdigest(),bank=pitches))
                selected=True
                break
            print(speaker,"kept" if selected else "skipped",len(kept),flush=True)
            if len(kept)==args.n:
                break
    assert len(kept)==args.n, len(kept)
    ffmpeg=subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0]
    rendered=dict(archive=args.archive.name,archive_sha=checksum(args.archive),code_sha=checksum(Path(__file__)),
                  sample_rate=RATE,frames=LENGTH,nominal_cent_differences=args.levels,tempo=TWO_TEMPOS,
                  soundfile=sf.__version__,ffmpeg=ffmpeg,items=kept)
    with (root/"manifest.json").open("x") as f:
        json.dump(rendered,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
