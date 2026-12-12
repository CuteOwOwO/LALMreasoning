"""Stress-test full-information segmentation on previously unused textures."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v171_*"))
sys.path.insert(0, str(PARENT))
import experiment as pilot

pilot.HERE = HERE
V081 = next(HERE.parent.glob("v081_*"))
SEED = 1721213
SNRS = (-6,-12)


def rms(x):
    return np.sqrt(np.mean(x*x))


def prepare():
    v171 = json.loads((PARENT/"manifest.json").read_text())
    used = {b["source"] for b in v171["blocks"]}
    source = V081/"manifest.json"
    by_category = {c:{} for c in pilot.TYPES}
    for row in json.loads(source.read_text()):
        c = row["category"]
        if c in by_category and row["source"] not in used:
            by_category[c].setdefault(row["source"], row)
    rng = np.random.default_rng(SEED)
    chosen = [rng.permutation(sorted(by_category[c]))[:6] for c in pilot.TYPES]
    blocks = []
    for i, old in enumerate(v171["blocks"][:12]):
        category = old["category"]
        bg = by_category[pilot.TYPES[category]][chosen[category][i//2]]
        texture = pilot.load(Path(bg["paths"]["sound"]), bg["sha"]["sound"])
        texture = np.pad(texture[:5*pilot.RATE], (0,max(0,5*pilot.RATE-len(texture)))) * .035
        window = slice(2*pilot.RATE,3*pilot.RATE)
        words = [c["word"] for c in old["originals"]]
        jobs = []
        for wi, snr in itertools.product(range(2),SNRS):
            ref = old["originals"][wi]
            voiced = pilot.load(pilot.V159/ref["path"],ref["sha"])
            texture_rms = rms(texture[window])
            assert texture_rms > .001
            signal = texture.copy()
            signal[window] += voiced * texture_rms * 10**(snr/20)
            signal *= min(1.,.98/np.abs(signal).max())
            views = pilot.assets(i,f"{wi}_{snr}",signal)
            old_jobs = [j for j in old["jobs"] if j["word_index"]==wi]
            assert len(old_jobs)==16
            jobs.extend([dict(j,snr=snr,waves=views[j["view"]]) for j in old_jobs])
        blocks.append(dict(id=i,category=category,source=bg["source"],speaker=old["speaker"],
                           originals=old["originals"],background=bg,jobs=jobs))
    pilot.write_manifest(HERE,SEED,blocks,background_bank=pilot.digest(source),
                         v171_manifest=pilot.digest(PARENT/"manifest.json"))


def analyze():
    # Keep the analysis at the independent background-source level.
    data = pilot.unpack(HERE)
    by_snr = {}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0,len(data),(15000,len(data)))
    for snr in (*SNRS, "pooled"):
        filtered = [{(v,t):[j for j in rows if (j["view"],j["arm"])==(v,t) and (snr=="pooled" or j["snr"]==snr)]
                     for v,t in itertools.product(pilot.VIEWS,("word","background"))} for b,rows in data]
        scores = {}
        tokens = {}
        contrasts = {}
        for key in filtered[0]:
            scores[" ".join(key)] = sum(j["ok"] for block in filtered for j in block[key])
        manifest = json.loads((HERE/"manifest.json").read_text())
        for block in manifest["blocks"]:
            pred = json.loads((HERE/"omni"/f"{block['id']:03}.json").read_text())["rows"]
            for job,row in zip(block["jobs"],pred,strict=True):
                if snr=="pooled" or job["snr"]==snr:
                    tokens.setdefault(job["view"],set()).add(row["audio_tokens"])
        for task in ("word","background"):
            x = np.array([np.mean([j["ok"] for j in b["aligned",task]]) -
                          np.mean([j["ok"] for j in b["offset",task]]) for b in filtered])
            contrasts[task] = [x.mean(),*np.quantile(x[draws].mean(axis=1),[.025,.975])]
        by_snr[snr] = dict(correct=scores,n_per_arm=sum(len(b["whole","word"]) for b in filtered),alignment_gain=contrasts,
                           unique_token_counts={k:sorted(v) for k,v in tokens.items()})
    (HERE/"by_snr.json").write_text(json.dumps(by_snr,indent=2)+"\n")
    print(json.dumps(by_snr))


if __name__ == "__main__":
    {"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
