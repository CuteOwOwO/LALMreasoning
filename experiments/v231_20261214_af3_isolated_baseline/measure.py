"""Re-evaluate Audio Flamingo 3 with one waveform per native forward."""
import importlib.util
import json
from pathlib import Path
import platform
import time
import torch
from transformers import AudioFlamingo3ForConditionalGeneration

ROOT=Path(__file__).resolve().parent
parent=next(ROOT.parent.glob("v225_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("af3_native",parent)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
p=m.p


@torch.inference_mode()
def main():
    gpu=p.gpu_preflight()
    weights={f.name:p.sha(f) for f in sorted(m.AF3.glob("model-*.safetensors"))}
    previous=json.loads((m.ROOT/"audio_flamingo3"/"runtime.json").read_text())
    assert previous["weights"]==weights and previous["revision"]==m.REV
    p.gpu_preflight()
    torch.manual_seed(2251212+2)
    torch.backends.cuda.matmul.allow_tf32=False
    proc=p.AutoProcessor.from_pretrained(m.AF3,local_files_only=True)
    proc.tokenizer.padding_side="left"
    net=AudioFlamingo3ForConditionalGeneration.from_pretrained(m.AF3,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    ids,variants=p.label_ids(proc.tokenizer,"audio_flamingo3")
    manifest=p.MATERIAL/"manifest.json"
    sources=json.loads(manifest.read_text())["items"]
    schedule=list(m.word_cases(sources))+list(p.cases(sources,(-500,500)))
    dest=ROOT/"audio_flamingo3"
    dest.mkdir()
    with (dest/"runtime.json").open("x") as f:
        json.dump(dict(gpu=gpu,host=platform.node(),model=m.REV,weights=weights,seed=2251214,batch=1,
                       torch=torch.__version__,transformers=p.transformers.__version__,manifest=p.sha(manifest),
                       code=p.sha(Path(__file__)),plan=p.sha(ROOT/"PLAN.md")),f,indent=2)
    with (dest/"predictions.jsonl").open("x") as f:
        for i, case in enumerate(schedule):
            tick=time.monotonic()
            bundle=m.inputs(proc,"audio_flamingo3",[case]).to("cuda")
            bundle["input_features"]=bundle["input_features"].bfloat16()
            mask=bundle["input_ids"]==net.config.audio_token_id
            assert int((mask & ~mask.roll(1,1)).sum())==1
            row=net(**bundle,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            vals=[row[ids[k][0]].item() for k in ("A","B")]
            pooled=[row[variants[k]].logsumexp(0).item() for k in ("A","B")]
            f.write(json.dumps(dict(case[0],logits=vals,pooled=pooled,top=proc.tokenizer.decode([int(row.argmax())]).strip()))+"\n")
            f.flush()
            if i%32==0:
                print(i,len(schedule),round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    main()
