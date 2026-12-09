"""Frozen-model recognition probabilities and two-order knowledge readouts."""
import hashlib
import json
import os
import platform
import socket
import subprocess
from pathlib import Path

import librosa
import numpy as np
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

HERE = Path(__file__).resolve().parent
V6 = next(HERE.parent.glob("v006_*"))
MODEL = json.loads((V6 / "config.json").read_text())["model"]
ANIMALS = ["dog", "cat", "cow", "pig"]
SYSTEM = "<|im_start|>user\n"
TURN = "<|im_end|>\n<|im_start|>assistant\n"
ANCHOR = "\nInput complete."
AUDIO = "<|audio_bos|><|AUDIO|><|audio_eos|>"
SEED = 20261210


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def make_queries():
    qs = []
    for key, q, stem in [
        ("recognition0", "Identify the animal seen or heard in the input.", "The animal is a"),
        ("recognition1", "What species does the input name or depict?", "The most likely animal is a"),
    ]:
        qs.append((key, " " + q + TURN + stem, [" " + a for a in ANIMALS]))
    for split, items in json.loads((HERE / "items.json").read_text()).items():
        for i, (q, dog, cow) in enumerate(items):
            for rev, (a, b) in enumerate([(dog, cow), (cow, dog)]):
                suffix = f" Answer about the animal in the input. {q} (a) {a} (b) {b}. Answer with one option letter." + TURN + "The correct option is"
                qs.append((f"{split}_{i}_{rev}", suffix, [" a", " b"]))
    return qs


class PrefixCaptured(Exception):
    pass


@torch.inference_mode()
def main():
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = proc.tokenizer
    queries = make_queries()
    def ids(s):
        return tok(s, add_special_tokens=False)["input_ids"]
    for _, suffix, labels in queries:
        for label in labels:
            assert len(ids(label)) == 1 and ids(suffix+label) == ids(suffix)+ids(label)
    rows = [r for r in map(json.loads,(V6/"manifest.jsonl").read_text().splitlines())
            if r["concept"] == "dog" and r["item"] < 32]
    assert len(rows) == 96
    rows = [dict(sample_id="control_"+k, modality="text", text=s) for k,s in
            [("dog","This is a dog."),("cow","This is a cow."),("blank","")]] + rows
    snap = subprocess.check_output(["nvidia-smi"], text=True)
    free, total = torch.cuda.mem_get_info()
    assert free > 19.2*1024**3
    torch.cuda.set_per_process_memory_fraction(19*1024**3/total)
    torch.manual_seed(SEED)
    hashes = {p.name:sha(p) for p in [V6/"manifest.jsonl", HERE/"run.py", HERE/"protocol.md", HERE/"items.json"]}
    env = dict(model=MODEL, torch=torch.__version__, transformers=transformers.__version__,
               seed=SEED, host=socket.gethostname(), gpu=os.environ['CUDA_VISIBLE_DEVICES'],
               gpu_snapshot=snap, inputs=hashes, python=platform.python_version())
    folder = HERE/"records"
    folder.mkdir(exist_ok=True)
    meta = HERE/"runtime.json"
    if meta.exists():
        assert json.loads(meta.read_text())["inputs"] == hashes
    else:
        save(meta, env)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).to("cuda").eval()
    lm = model.language_model
    emb = lm.get_input_embeddings()
    for idx, row in enumerate(rows):
        dest = folder/(row["sample_id"]+".json")
        if dest.exists():
            continue
        sound = row["modality"] != "text"
        prefix = SYSTEM + (AUDIO if sound else row["text"]) + ANCHOR
        args = {}
        digest = None
        if sound:
            path = row["waveform_path"]
            digest = sha(path)
            assert digest == row["source_sha256" if row["modality"]=="sound" else "tts_sha256"]
            args = dict(audio=[librosa.load(path,sr=16000)[0]],sampling_rate=16000)
        inp = proc(text=prefix,return_tensors="pt",**args).to("cuda")
        if sound:
            # Capture the real wrapper's merged audio/text prefix before the decoder.
            # Every suffix shares that same prefix.
            captured = []
            def take(module, pos, kwargs):
                captured.append(kwargs["inputs_embeds"])
                raise PrefixCaptured
            hook = lm.register_forward_pre_hook(take, with_kwargs=True)
            try:
                model(**inp)
            except PrefixCaptured:
                pass
            finally:
                hook.remove()
            prefix_emb = captured[0][0]
        else:
            prefix_emb = emb(inp["input_ids"])[0]
        results = {}
        for start in range(0, len(queries), 6):
            chunk = queries[start:start+6]
            seqs = []
            for _, suffix, _ in chunk:
                assert ids(prefix+suffix) == ids(prefix)+ids(suffix)
                seqs.append(torch.cat([prefix_emb,emb(torch.tensor(ids(suffix),device="cuda"))]))
            lengths = torch.tensor([len(s) for s in seqs],device="cuda")
            padded = torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True)
            mask = torch.arange(padded.shape[1],device="cuda")[None,:] < lengths[:,None]
            hidden = lm.model(inputs_embeds=padded,attention_mask=mask,use_cache=False).last_hidden_state
            logits = lm.lm_head(hidden[torch.arange(len(chunk)),lengths-1]).float()
            for j,(key, _, labels) in enumerate(chunk):
                vals = logits[j,[ids(l)[0] for l in labels]]
                results[key] = dict(logits=vals.tolist(),conditional=vals.softmax(0).tolist(),
                                    full=(vals-logits[j].logsumexp(0)).exp().tolist())
        tmp = dest.with_suffix(".tmp")
        save(tmp,dict(id=row["sample_id"],prefix_tokens=len(prefix_emb),wave_sha=digest,answers=results))
        tmp.replace(dest)
        if idx%8==0:
            print(idx+1,len(rows),row["sample_id"],flush=True)
    save(HERE/"complete.json",dict(records={p.name:sha(p) for p in sorted(folder.glob("*.json"))}))

if __name__=="__main__":
    main()
