"""Verify the batched prefix readout against the public audio+LM forward."""
import json
import subprocess
import sys
from pathlib import Path

import librosa
import torch
from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration

import run as current
from importlib.util import spec_from_file_location,module_from_spec

v31=next(current.HERE.parent.glob("v031_*"))
spec=spec_from_file_location("previous_forward",v31/"run.py")
previous=module_from_spec(spec)
spec.loader.exec_module(previous)

@torch.inference_mode()
def main():
    print(subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv"],text=True))
    free,total=torch.cuda.mem_get_info()
    assert free>19.2*1024**3
    torch.cuda.set_per_process_memory_fraction(19*1024**3/total)
    p=AutoProcessor.from_pretrained(current.MODEL,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(current.MODEL, dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).to("cuda").eval()
    rows=[r for r in map(json.loads,(current.V6/"manifest.jsonl").read_text().splitlines()) if r["pair_id"]=="dog_01"]
    out=[]
    for row in rows:
        args={}
        modal=row["modality"]
        if modal!="text":
            args=dict(audio=[librosa.load(row["waveform_path"],sr=16000)[0]],sampling_rate=16000)
        for implementation in [previous,current]:
            qs=implementation.make_queries()
            for key,suffix,words in [qs[0],qs[-1]]:
                prefix=current.SYSTEM+(row["text"] if modal=="text" else current.AUDIO)+current.ANCHOR
                inp=p(text=prefix+suffix,return_tensors="pt",**args).to("cuda")
                logits=model(**inp,use_cache=False).logits[0,-1].float()
                ids=[p.tokenizer(w,add_special_tokens=False)["input_ids"][0] for w in words]
                probs=logits[ids].softmax(0).cpu()
                ref=json.loads((implementation.HERE/"records"/(row["sample_id"]+".json")).read_text())["answers"][key]
                delta=float((probs-torch.tensor(ref["conditional"])).abs().max())
                out.append(dict(subject=row["sample_id"],key=key,delta=delta,full_delta=float((logits.softmax(0)[ids].cpu()-torch.tensor(ref["full"])).abs().max())))
    print(out)
    current.save(current.HERE/"forward_check.json",out)

if __name__=="__main__":
    main()
