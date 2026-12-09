"""Extract only the locked L31 anchor from new recordings using the v006 prefix."""
import csv
import hashlib
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
from decode import HERE,V6,rows,sha


def pcm(path):
    a,sr=sf.read(path,dtype="float32",always_2d=True)
    h=hashlib.sha256(str((sr,a.shape)).encode()+a.tobytes()).hexdigest()
    return h,len(a)/sr


def main():
    assert not (HERE/"points").exists()
    seed=20261209
    root=Path("/mnt/local/i_Angus/mai-sakura/data/Animal")
    old=[r for r in rows(V6/"manifest.jsonl") if r["modality"]=="sound"]
    old_pcm={pcm(r["audio_path"])[0] for r in old}
    seen=set(old_pcm)
    cases=[]
    for r in csv.DictReader((root/"metadata.csv").open()):
        path=root/"audio"/r["file"]
        h,duration=pcm(path)
        if h in seen or duration>30:continue
        seen.add(h)
        cases.append(dict(id="new_"+str(len(cases)),kind="new",gold=r["attribute_label"],path=str(path),
                          pcm_sha=h,seconds=duration,file_sha=sha(path)))
    for r in old:
        if r["split"]=="test" and r["item"]==30:
            cases.append(dict(id=r["sample_id"],kind="parity",gold=r["concept"],path=r["audio_path"]))
    sr=16000
    noise=np.random.default_rng(seed)
    synth={"silence":np.zeros(sr),"tone":.2*np.sin(2*np.pi*440*np.arange(sr)/sr),"noise":noise.normal(0,.1,sr)}
    cases += [dict(id=k,kind="synthetic",gold=None) for k in synth]
    (HERE/"manifest.json").write_text(json.dumps(cases,indent=2)+"\n")
    weights=Path(json.loads((V6/"config.json").read_text())["model"])
    gpu=subprocess.check_output(["nvidia-smi"],text=True)
    free,total=torch.cuda.mem_get_info()
    assert free>19.2*1024**3
    torch.cuda.set_per_process_memory_fraction(18.5*1024**3/total)
    torch.manual_seed(seed)
    p=AutoProcessor.from_pretrained(weights,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(weights,dtype=torch.bfloat16,
             attn_implementation="sdpa",local_files_only=True).to("cuda:0").eval()
    model.requires_grad_(False)
    raw=p.apply_chat_template([{"role":"user","content":[{"type":"audio","audio_url":"input.wav"},
            {"type":"text","text":"\nInput complete."}]}],add_generation_prompt=False,tokenize=False)
    raw=re.sub(r"\A<\|im_start\|>system\n.*?<\|im_end\|>\n","",raw,count=1,flags=re.S)
    raw=raw[:raw.index("Input complete.")+len("Input complete.")]
    assert p.feature_extractor.sampling_rate==sr
    out=HERE/"points"
    out.mkdir()
    start=time.monotonic()
    for r in cases:
        wave=synth[r["id"]].astype("float32") if r["kind"]=="synthetic" else librosa.load(r["path"],sr=sr)[0]
        inputs=p(text=raw,audio=[wave],sampling_rate=sr,return_tensors="pt",padding=True).to("cuda:0")
        captures=[]
        def capture(module,args,output):
            state=output[0] if isinstance(output,tuple) else output
            captures.append(state[0,-1].float().half().cpu().numpy())
        hook=model.language_model.model.layers[30].register_forward_hook(capture)
        try:
            with torch.inference_mode():model(**inputs,use_cache=False)
        finally:hook.remove()
        assert len(captures)==1 and np.isfinite(captures[0]).all()
        np.save(out/(r["id"]+".npy"),captures[0])
    meta=dict(gpu=gpu,visible=os.environ["CUDA_VISIBLE_DEVICES"],host=socket.gethostname(),seed=seed,
              model=str(weights),torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,
              librosa=librosa.__version__,sf=sf.__version__,seconds=time.monotonic()-start,prompt=raw,
              hashes={str(f):sha(f) for f in [HERE/"protocol.md",HERE/"extract.py",HERE/"manifest.json",root/"metadata.csv",V6/"manifest.jsonl",weights/"config.json"]},
              point_sha={f.name:sha(f) for f in sorted(out.glob("*.npy"))})
    (HERE/"runtime.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":main()
