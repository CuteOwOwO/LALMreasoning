"""v177 staged inference only. Scoring loop adapted from v153."""
import json
from pathlib import Path
import platform
import sys
import time
from functools import lru_cache

import librosa
import torch
import transformers


from pilot import SEED, REV, audit, generate
from analyze import SMOKE, EXPECTED
PARENT = next(Path(__file__).resolve().parent.parent.glob("v153_*"))
sys.path.insert(0, str(PARENT))
from stimuli import SUFFIX

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob("v084_*"))))
from run import MODEL, REVISION, Runner, ensure_gpu_idle, sha, write
from cached_worker import ExtractorCache





@lru_cache(maxsize=32)
def waveform(path, digest, gain):
    assert sha(path) == digest
    data, _ = librosa.load(path, sr=16000)
    return data * gain


@torch.inference_mode()
def main(stage):
    assert stage in ("smoke","rest")
    kind = "omni"
    directories = [HERE]
    raw = (HERE/"manifest.json").read_bytes()
    assert sha(HERE/"manifest.json") == EXPECTED and REVISION == REV
    assert json.loads(raw) == json.loads(json.dumps(generate()))
    audit(json.loads(raw),check_files=True)
    reference = json.loads(next(HERE.parent.glob("v176_*/runtime_omni.json")).read_bytes())
    weight_hashes = {p.name:sha(p) for p in MODEL.glob("*.safetensors")}
    assert weight_hashes == reference["weights"]
    if stage == "rest":
        check = json.loads((HERE/"smoke.json").read_bytes())
        assert check['manifest']==EXPECTED and all(check['checks'].values())
        for idx,digest in check['outputs'].items():
            assert sha(HERE/'omni'/f'{int(idx):03}.json')==digest
    runtime = HERE/f"runtime_{stage}.json"
    assert not runtime.exists(), "Use a fresh run, never overwrite a previous runtime"
    ids = [b["id"] for b in json.loads(raw)["blocks"] if (b["id"] in SMOKE)==(stage=="smoke")]
    assert not any((HERE/"omni"/f"{idx:03}.json").exists() for idx in ids)
    torch.manual_seed(SEED)
    resource = ensure_gpu_idle()
    started = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runner = Runner()
    proc, net = runner.proc, runner.net
    revision = REVISION
    proc.feature_extractor = cache = ExtractorCache(proc.feature_extractor)
    tokenizer = proc.tokenizer
    base = tokenizer.encode(SUFFIX, add_special_tokens=False)
    options = []
    for word in ("A", "B"):
        tokens = tokenizer.encode(SUFFIX + word, add_special_tokens=False)
        assert tokens[:-1] == base
        options.append(tokens[-1])
    provenance = dict(
        resource=resource, host=platform.node(), revision=revision,
        weights=weight_hashes,
        torch=torch.__version__, transformers=transformers.__version__,
        python=platform.python_version(), librosa=librosa.__version__, argv=sys.argv,
        dtype="bfloat16", attn="sdpa", options=options, started=started,
        scripts={str(p.relative_to(HERE.parent)):sha(p) for p in
                 (Path(__file__).resolve(), PARENT / "stimuli.py", HERE / "pilot.py", HERE / "analyze.py",
                  next(HERE.parent.glob("v081_*/measure.py")), next(HERE.parent.glob("v081_*/common.py")),
                  next(HERE.parent.glob("v064_*/engine.py")),
                  next(HERE.parent.glob("v084_*/cached_worker.py")),
                  next(HERE.parent.glob("v084_*/run.py")))},
    )
    for directory in directories:
        run_started = time.time()
        manifest = directory / "manifest.json"
        digest = sha(manifest)
        data = json.loads(manifest.read_text())
        torch.manual_seed(data["seed"])
        write(runtime,
              dict(provenance, manifest=digest, seed=data["seed"], stage=stage, ids=ids))
        outdir = directory / kind
        outdir.mkdir(exist_ok=True)
        for block in data["blocks"]:
            output = outdir / f"{block['id']:03}.json"
            if block["id"] not in ids:
                continue
            assert not output.exists()
            cache.entries.clear()
            rows = []
            for job in block["jobs"]:
                waves = [waveform(str(directory / r["path"]), r["sha"], r.get("gain", 1.0))
                         for r in job["waves"]]
                args = dict(audio=waves, sampling_rate=16000) if waves else {}
                inp = proc(text=job["prompt"] + SUFFIX, return_tensors="pt", **args).to("cuda")
                mask = inp.input_ids[0] == net.config.audio_token_index
                starts = mask & ~mask.roll(1)
                assert int(starts.sum()) == len(waves)
                logits = net(**inp, use_cache=False).logits[0, -1].float()
                rows.append(dict(
                    logits=logits[options].tolist(),
                    probs=logits.softmax(0)[options].tolist(),
                    top=tokenizer.decode([logits.argmax().item()]),
                    audio_tokens=int(mask.sum()), input_tokens=int(inp.input_ids.shape[-1]),
                ))
            write(output, dict(manifest=digest, rows=rows))
            print(directory.name, block["id"], flush=True)
        print(directory.name, "completed in", round(time.time() - run_started, 1), "seconds", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
