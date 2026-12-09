import hashlib,itertools,json,os,subprocess,time
from pathlib import Path
import numpy as np
import torch,transformers
from transformers import AutoTokenizer,Qwen2AudioForConditionalGeneration

HERE=Path(__file__).resolve().parent
B=next(HERE.parent.glob("v028_*/batch_05"))
MODEL=json.loads((B/"runtime.json").read_text())["model"]
TEXT={"human":"A human being.","laughter":"Laughter.","dog":"A dog.","bark":"A barking sound.","bell":"A bell."}
LET="ABC"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def questions():
    tags=["red","green","blue"]
    for perm in itertools.permutations(range(3)):
        rules=", ".join(f"{c} goes to {tags[i]}" for c,i in zip(["a person","a dog","a bell"],perm))
        yield "rule",f"Apply this rule to the source: {rules}. Which channel should receive it? (A) red (B) green (C) blue.",[LET[i] for i in perm]
    items=[
        ("Which response could the source typically give if asked to introduce itself?",["say its own name","wag its tail","ring when struck"]),
        ("Which expert normally examines this kind of source?",["a physician","a veterinarian","a bell maker"]),
        ("Which task could this source typically perform?",["translate a sentence","follow a scent trail on four legs","chime the hour"])]
    for q,options in items:
        for shift in range(3):
            opts=options[shift:]+options[:shift]
            yield "knowledge",q+" "+" ".join(f"({LET[i]}) {o}" for i,o in enumerate(opts)),[LET[opts.index(o)] for o in options]

def main():
    assert not (HERE/"new_answers.jsonl").exists()
    gpu=subprocess.check_output(["nvidia-smi"],text=True)
    free,total=torch.cuda.mem_get_info()
    assert free>19.2*1024**3
    torch.cuda.set_per_process_memory_fraction(19*1024**3/total)
    start=time.monotonic()
    torch.manual_seed(20261210)
    bmeta=json.loads((B/"runtime.json").read_text());assert sha(B/"points.npz")==bmeta["artifact_hashes"]["points.npz"]
    z=np.load(B/"points.npz")
    soft={f"point{i}":v for i,v in enumerate(z["optimized"])}
    soft.update(jitter=z["jitter"][5],initial=z["initial"][5],walk=z["walk"][5],zero=z["zero"][0])
    t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    m=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
    lm=m.language_model.to("cuda").eval()
    del m
    lm.requires_grad_(False)
    meta=dict(model=MODEL,torch=torch.__version__,transformers=transformers.__version__,gpu=gpu,device=os.environ["CUDA_VISIBLE_DEVICES"],
              seed=20261210,hashes={str(p):sha(p) for p in [B/"points.npz",HERE/"protocol.md",HERE/"run.py",HERE/"score.py"]})
    with (HERE/"new_answers.jsonl").open("x") as log,torch.no_grad():
        for n,(family,q,keys) in enumerate(questions()):
            for arm in [None,*TEXT]:
                content="<|audio_bos|><|AUDIO|><|audio_eos|>" if arm is None else TEXT[arm]
                ids=t(f"<|im_start|>user\n{content}\n{q} Answer with the option letter only.<|im_end|>\n<|im_start|>assistant\n",add_special_tokens=False,return_tensors="pt").input_ids.to("cuda")
                names=list(soft) if arm is None else [arm]
                ids=ids.expand(len(names),-1)
                e=lm.get_input_embeddings()(ids)
                if arm is None:
                    pos=int((ids[0]==t.convert_tokens_to_ids("<|AUDIO|>")).nonzero().item())
                    e[:,pos,:]=torch.as_tensor(np.stack(list(soft.values())),device="cuda",dtype=e.dtype)
                output=lm.generate(input_ids=ids,inputs_embeds=e,attention_mask=torch.ones_like(ids),do_sample=False,
                    max_new_tokens=24,pad_token_id=t.pad_token_id,eos_token_id=[t.eos_token_id,t.convert_tokens_to_ids("<|im_end|>")])
                for name,seq in zip(names,output[:,ids.shape[1]:]):
                    key=keys[1 if name in ("dog","bark") else 2 if name=="bell" else 0]
                    log.write(json.dumps(dict(arm=name,q=n,family=family,prompt=q,key=key,
                        answer=t.decode(seq,skip_special_tokens=True).strip(),tokens=seq.tolist()))+"\n")
    meta.update(seconds=time.monotonic()-start,responses_sha=sha(HERE/"new_answers.jsonl"))
    (HERE/"runtime.json").write_text(json.dumps(meta,indent=2)+"\n")
if __name__=="__main__":main()
