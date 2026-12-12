"""Score exact-sample audio views on a local word and a background texture."""
import itertools
import json
from pathlib import Path
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
V121 = next(HERE.parent.glob("v121_*"))
V159 = next(HERE.parent.glob("v159_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v164_*"))))
from prepare import unpack
from stimuli import AUDIO, RATE, START, digest, save, write_manifest

SEED = 1711213
TYPES = ("rain", "crackling_fire")
LABELS = ("rain", "crackling fire")
VIEWS = ("whole", "aligned", "offset", "crop")


def load(path, sha):
    assert digest(path) == sha, path
    with wave.open(str(path), "rb") as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        sample_rate = source.getframerate()
        data = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(float)
    if sample_rate != RATE:
        data = np.interp(np.arange(round(len(data)*RATE/sample_rate))*sample_rate/RATE,
                         np.arange(len(data)), data)
    data -= data.mean()
    return data / np.sqrt(np.mean(data**2))


def read_pcm(path):
    with wave.open(str(path), "rb") as f:
        return f.readframes(f.getnframes())


def assets(index, word_index, samples):
    assert len(samples) == 5*RATE and np.max(np.abs(samples)) < .99
    stem = f"{index:02}_{word_index}"
    splits = ([1, 3] if (index//2) % 2 == 0 else [2, 4])
    out = {"whole":[save(HERE,f"{stem}_full",samples)]}
    for kind, cuts in (("aligned",[2,3]),("offset",splits)):
        out[kind] = [save(HERE, f"{stem}_{kind}_{i}",part)
                     for i, part in enumerate(np.split(samples, (np.array(cuts)*RATE).astype(int)))]
        file_bytes = b"".join(read_pcm(HERE/r["path"]) for r in out[kind])
        assert file_bytes == read_pcm(HERE/out["whole"][0]["path"])
    out["crop"] = [out["aligned"][1]]
    return out


def prepare():
    background_manifest = V121/"manifest.json"
    voice_manifest = V159/"manifest.json"
    groups = {c:{} for c in TYPES}
    for b in json.loads(background_manifest.read_text())["blocks"]:
        for t in b["targets"]:
            if t["category"] in groups:
                groups[t["category"]][t["source"]] = t
    seed = np.random.default_rng(SEED)
    choices = [seed.permutation(sorted(groups[c]))[:8] for c in TYPES]
    # The archive's 16 speaker episodes are disjoint, as are background source IDs.
    voices = json.loads(voice_manifest.read_text())["blocks"][:16]
    blocks = []
    for idx, voice in enumerate(voices):
        category = idx % 2
        source = choices[category][idx//2]
        bg = groups[TYPES[category]][source]
        noise = load(Path(bg["paths"]["sound"]),bg["sha"]["sound"])
        # Pad a resampling rounding difference at the endpoint, if any.
        noise = np.pad(noise[:5*RATE], (0, max(0, 5*RATE-len(noise)))) * .035
        assert len(noise) == 5 * RATE
        clip_ids = voice["pairs"][0][1]
        refs = [voice["clips"][i] for i in clip_ids]
        words = [r["word"] for r in refs]
        jobs = []
        for w, ref in enumerate(refs):
            spoken = load(V159/ref["path"],ref["sha"]) * .055
            assert len(spoken) == RATE
            sig = noise.copy()
            sig[2*RATE:3*RATE] += spoken
            scale = min(1., .98 / np.abs(sig).max())
            clips = assets(idx,w,sig*scale)
            for kind, task, flip in itertools.product(VIEWS,("word","background"),range(2)):
                answers = words if task == "word" else LABELS
                gold = (w if task == "word" else category) ^ flip
                opts = answers[::-1] if flip else answers
                front = " ".join(AUDIO for _ in clips[kind])
                prompt = ("Which English word was spoken once?" if task=="word"
                          else "Which background sound was playing behind the spoken word?")
                jobs.append(dict(arm=task,view=kind,gold=gold,flip=flip,word_index=w,gain_after_mix=scale,
                                 waves=clips[kind],
                                 prompt=f"{START}{front}\n{prompt}\nA: {opts[0]}\nB: {opts[1]}\nReply with just A or B.\n"))
        blocks.append(dict(id=idx,category=category,source=source,speaker=refs[0]["speaker"],
                           originals=refs,background=bg,jobs=jobs))
    write_manifest(HERE,SEED,blocks,v121_manifest=digest(background_manifest),v159_manifest=digest(voice_manifest))


def analyze():
    blocks = unpack(HERE)
    units = []
    for b, rows in blocks:
        scores = {}
        for view, task in itertools.product(VIEWS,("word","background")):
            group = [r for r in rows if (r["view"],r["arm"]) == (view,task)]
            assert len(group)==4
            scores[f"{view}_{task}"] = dict(acc=np.mean([r["ok"] for r in group]),
                                            margin=np.mean([(1-2*r["gold"])*r["score"] for r in group]))
        units.append(scores)
    draws = np.random.default_rng(SEED).integers(0,len(units),(15000,len(units)))

    def interval(x):
        x = np.array(x)
        return [x.mean(),*np.quantile(x[draws].mean(axis=1),[.025,.975])]

    summary = {key:{m:interval([u[key][m] for u in units]) for m in metrics}
               for key,metrics in units[0].items()}
    deltas = {}
    for task, (a,b) in itertools.product(("word","background"),itertools.combinations(VIEWS,2)):
        deltas[f"{a}-{b}_{task}"] = interval([u[f"{a}_{task}"]["acc"]-u[f"{b}_{task}"]["acc"] for u in units])
    (HERE/"results.json").write_text(json.dumps(dict(summary=summary,deltas=deltas,units=units),indent=2)+"\n")
    print(json.dumps(dict(summary=summary,deltas=deltas),indent=2))


if __name__ == "__main__":
    {"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
