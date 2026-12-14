"""Generate deterministic noise variants with a shared gain per recording."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent
PILOT = next(ROOT.parent.glob("v248_*"))
LEVELS = (None,12,3,-6)
SEED = 2511214


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms(samples):
    return float(np.sqrt(np.mean(samples**2)))


def main():
    upstream = PILOT/"manifest.json"
    data = json.loads(upstream.read_text())
    manifests = {snr:deepcopy(data) for snr in LEVELS}
    folders = {snr:ROOT/f"material-{snr if snr is not None else 'clean'}" for snr in LEVELS}
    for folder in folders.values():
        (folder/"audio").mkdir(parents=True)
    for index,row in enumerate(data["items"]):
        ref = row["bank"]["0"]["wav"][0]
        file = PILOT/"audio"/ref["file"]
        assert sha(file)==ref["sha"]
        with wave.open(str(file),"rb") as raw:
            assert raw.getparams()[:3]==(1,2,16000)
            signal = np.frombuffer(raw.readframes(raw.getnframes()),dtype="<i2").astype(np.float64)/32768.
        noise = np.random.default_rng(np.random.SeedSequence([SEED,index])).standard_normal(len(signal))
        noise -= noise.mean()
        noise *= rms(signal)/rms(noise)
        variants = {snr:signal + (noise * 10**(-snr/20) if snr is not None else 0) for snr in LEVELS}
        gain = min(1.,.999/max(np.max(np.abs(v)) for v in variants.values()))
        for snr,mixed in variants.items():
            output = folders[snr]/"audio"/file.name
            with wave.open(str(output),"wb") as result:
                result.setparams((1,2,16000,0,"NONE","not compressed"))
                result.writeframes(np.rint(32768*gain*mixed).astype("<i2").tobytes())
            target = manifests[snr]["items"][index]
            target["bank"]["0"]["wav"][0]["sha"] = sha(output)
            target["augmentation"] = dict(source=ref["sha"],seed=[SEED,index],gain=gain,snr_db=snr,
                measured_snr_db=(20*np.log10(rms(signal)/rms(mixed-signal)) if snr is not None else None))
    for snr,folder in folders.items():
        manifests[snr].update(material_code=sha(Path(__file__)),clean_manifest=sha(upstream))
        (folder/"manifest.json").write_text(json.dumps(manifests[snr],indent=2)+"\n")


if __name__ == "__main__":
    main()
