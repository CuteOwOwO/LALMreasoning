"""Run direct Yes/No and untrained rep similarity on the v186 TTS waveforms."""
import json
from functools import lru_cache
from pathlib import Path
import platform
import sys
import time

import librosa
import numpy as np
import torch
import torch.nn.functional as F
import transformers

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v186_*"))
V84 = next(HERE.parent.glob("v084_*"))
sys.path.insert(0, str(V84))
from run import Runner, ensure_gpu_idle, START, AUDIO, SUFFIX, MODEL, REVISION, sha, write
from cached_worker import ExtractorCache

QUESTIONS = ("Are the two recordings spoken by the same voice?",
             "Are the two recordings spoken by two different voices?")
OPTIONS = ("Yes", "No")


@lru_cache(maxsize=64)
def wave(filename, digest):
    p = PARENT/filename
    assert sha(p) == digest
    y = librosa.load(p, sr=16000)[0]
    assert len(y) == 48000
    return y


@torch.inference_mode()
def main():
    assert not (HERE/"results").exists()
    resource = ensure_gpu_idle()
    manifest = PARENT/"manifest.json"
    mhash = sha(manifest)
    parent_runtime = json.loads((PARENT/"runtime_omni.json").read_text())
    assert mhash == parent_runtime["manifest"] and REVISION == parent_runtime["revision"]
    weights = {p.name: sha(p) for p in MODEL.glob("*.safetensors")}
    assert weights == parent_runtime["weights"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(1871214)
    model = Runner()
    model.proc.feature_extractor = cache = ExtractorCache(model.proc.feature_extractor)
    token = model.proc.tokenizer
    base = token.encode(SUFFIX)
    ids = [token.encode(SUFFIX+word)[-1] for word in OPTIONS]
    for word, tid in zip(OPTIONS, ids, strict=True):
        assert token.encode(SUFFIX+word) == base+[tid]
        assert token.decode([tid]) == word
    dirs = HERE/"results"
    dirs.mkdir()
    write(HERE/"runtime.json", dict(resource=resource, manifest=mhash, sha=sha(Path(__file__)),
          plan=sha(HERE/"PLAN.md"), host=platform.node(), python=platform.python_version(),
          librosa=librosa.__version__, torch=torch.__version__, transformers=transformers.__version__,
          seed=1871214, ids=ids, revision=REVISION, weights=weights))
    head = model.net.lm_head
    weight = head.weight.float()
    captured = []

    def inhead(module, args):
        captured.append(args[0][0, -1])
    handle = head.register_forward_pre_hook(inhead)
    started = time.monotonic()
    for b in json.loads(manifest.read_text())["blocks"]:
        cache.entries.clear()
        vecs = {}
        for clip in b["clips"]:
            y = wave(clip["path"], clip["sha"])
            inp = model.proc(text=START+AUDIO+SUFFIX, audio=[y], sampling_rate=16000,
                             return_tensors="pt").to("cuda")
            audio = model.net.get_audio_features(inp.input_features,
                                                 feature_attention_mask=inp.feature_attention_mask)
            assert audio.shape[0] == int((inp.input_ids == model.net.config.audio_token_index).sum())
            vecs[clip["voice"], clip["sentence"]] = F.normalize(audio.float().mean(dim=0), dim=0)
        distances = []
        for voice, other in (b["voices"], b["voices"][::-1]):
            a = vecs[voice, 0]
            distances.append(dict(voice=voice, same=float(a@vecs[voice, 1]), other=float(a@vecs[other, 1])))
        rows = []
        for j in b["jobs"]:
            if j["condition"] != "cross_sentence":
                continue
            q = QUESTIONS[j["mapping"]]
            query = (f"{START}Recording 1: {AUDIO}\nRecording 2: {AUDIO}\n"
                     f"{q} Reply with Yes or No only.\n{SUFFIX}")
            arrays = [wave(c["path"], c["sha"]) for c in j["waves"]]
            inp = model.proc(text=query, audio=arrays, sampling_rate=16000,
                             return_tensors="pt").to("cuda")
            mask = inp.input_ids[0] == model.net.config.audio_token_index
            assert int((mask & ~mask.roll(1)).sum()) == 2
            logits = model.net(**inp, use_cache=False).logits[0, -1]
            assert len(captured) == 1
            fp = torch.mv(weight, captured.pop().float())
            rows.append(dict(speaker=j["speaker"], order=j["order"], different=j["different"],
                             polarity=j["mapping"], gold=j["gold"], prompt=query,
                             bf=logits[ids].float().tolist(), fp=fp[ids].tolist(),
                             top=[token.decode([int(v.argmax())]) for v in (logits, fp)]))
        write(dirs/f"{b['id']:03}.json", dict(manifest=mhash, rows=rows, cosine=distances))
        print(b["id"], round(time.monotonic()-started, 1), flush=True)
    handle.remove()


if __name__ == "__main__":
    main()
