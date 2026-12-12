"""Score three-audio comparisons with the original audio processors."""
import json
from pathlib import Path
import platform
import sys
import time
from functools import lru_cache

import librosa
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration


HERE = next(Path(__file__).resolve().parent.parent.glob("v153_*"))
sys.path.insert(0, str(HERE))
from stimuli import SUFFIX
sys.path.insert(0, str(next(HERE.parent.glob("v084_*"))))
from run import MODEL, REVISION, Runner, ensure_gpu_idle, sha, write
from cached_worker import ExtractorCache

AUDIO_REV = "0a095220c30b7b31434169c3086508ef3ea5bf0a"
AUDIO_MODEL = Path("/mnt/local/i_Angus/hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots") / AUDIO_REV


@lru_cache(maxsize=32)
def waveform(path, digest, gain):
    assert sha(path) == digest
    data, _ = librosa.load(path, sr=16000)
    return data * gain


@torch.inference_mode()
def main(directories, kind):
    assert kind in ("omni", "audio")
    resource = ensure_gpu_idle()
    started = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if kind == "omni":
        runner = Runner()
        proc, net = runner.proc, runner.net
        weights, revision = MODEL, REVISION
    else:
        proc = AutoProcessor.from_pretrained(AUDIO_MODEL, local_files_only=True)
        net = Qwen2AudioForConditionalGeneration.from_pretrained(
            AUDIO_MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda").eval()
        weights, revision = AUDIO_MODEL, AUDIO_REV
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
        weights={p.name: sha(p) for p in sorted(weights.glob("*.safetensors"))},
        torch=torch.__version__, transformers=transformers.__version__,
        python=platform.python_version(), librosa=librosa.__version__, argv=sys.argv,
        dtype="bfloat16", attn="sdpa", options=options, started=started,
        scripts={str(p.relative_to(HERE.parent)):sha(p) for p in
                 (Path(__file__).resolve(), HERE / "stimuli.py",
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
        write(directory / f"runtime_{kind}_middle.json",
              dict(provenance, manifest=digest, seed=data["seed"]))
        outdir = directory / kind
        outdir.mkdir(exist_ok=True)
        for block in data["blocks"][20:26]:
            output = outdir / f"{block['id']:03}.json"
            if output.exists():
                old = json.loads(output.read_text())
                assert old["manifest"] == digest and len(old["rows"]) == len(block["jobs"])
                continue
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
                if job["arm"] == "free":
                    output_ids = net.generate(**inp, max_new_tokens=24, do_sample=False)
                    response = tokenizer.decode(output_ids[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
                    rows.append(dict(description=response, audio_tokens=int(mask.sum())))
                    continue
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
    main([Path(arg).resolve() for arg in sys.argv[1:-1]], sys.argv[-1])
