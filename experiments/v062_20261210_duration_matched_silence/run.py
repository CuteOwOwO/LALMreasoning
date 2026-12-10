"""Evaluate both fixed row orders on an exact-duration silent input per clip."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(next(HERE.parent.glob("v038_*"))))
from engine import Runner, V6, save, sha


def load_design(v):
    path = next(HERE.parent.glob(v+"_*"))/"run.py"
    spec = importlib.util.spec_from_file_location(v, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return path, module


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=int, choices=(0, 1))
    shard = parser.parse_args().shard
    designs = [load_design(v) for v in ("v060","v061")]
    runner = Runner([Path(__file__), HERE/"protocol.md", *(p for p, _ in designs)])
    folder = HERE/f"shard{shard}"
    folder.mkdir(exist_ok=True)
    meta = folder/"runtime.json"
    if meta.exists():
        assert json.loads(meta.read_text())["hashes"]==runner.meta["hashes"]
    else:
        save(meta, runner.meta)
    data = list(map(json.loads, (V6/"manifest.jsonl").read_text().splitlines()))
    hashes = {}
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        wave = Path(tmp)/"silence.wav"
        for g, pair in enumerate(designs[0][1].PAIRS):
            if g%2 != shard:
                continue
            queries = []
            for order, (path, module) in enumerate(designs):
                bank = list(module.queries(pair))
                stored = json.loads((path.parent/f"shard{shard}"/"queries.json").read_bytes())[str(g)]
                assert bank == stored
                queries.extend({**q,"id":f"{order}_{q['id']}"} for q in bank)
            prepared = runner.prepare(queries)
            rows = [r for r in data if r["modality"]=="sound" and r["concept"] in pair and r["item"]>=24]
            assert len(rows)==24
            for i, r in enumerate(rows):
                dest = folder/(r["sample_id"]+".json")
                if not dest.exists():
                    assert sha(r["waveform_path"])==r["source_sha256"]
                    info = sf.info(r["waveform_path"])
                    sf.write(wave, np.zeros(info.frames, dtype=np.int16), info.samplerate, subtype="PCM_16")
                    silent = dict(sample_id=r["sample_id"], modality="sound", concept="blank", waveform_path=str(wave),
                                  source_sha256=sha(wave))
                    record = runner.score(silent, prepared, batch=8)
                    for path, _ in designs:
                        natural = json.loads((path.parent/f"shard{shard}"/dest.name).read_bytes())
                        assert natural["prefix_tokens"]==record["prefix_tokens"] and natural["wave_sha"]==r["source_sha256"]
                    record.update(original_wave_sha=r["source_sha256"], frames=info.frames, rate=info.samplerate)
                    save(dest, record)
                hashes[dest.name]=sha(dest)
                if i%6==0:
                    print(g, i, r["sample_id"], round(time.monotonic()-start), flush=True)
    save(folder/"complete.json",dict(hashes=hashes, seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    main()
