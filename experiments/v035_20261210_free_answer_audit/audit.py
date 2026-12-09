import hashlib
import json
import os
import subprocess
from pathlib import Path

import librosa
import numpy as np
import torch
import transformers
from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration

HERE=Path(__file__).resolve().parent
V6=next(HERE.parent.glob("v006_*"))
V32=next(HERE.parent.glob("v032_*"))
MODEL=json.loads((V6/"config.json").read_text())["model"]
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def reciprocal():
    index=V6/"features_index.jsonl"
    rows={r['sample_id']:r for r in map(json.loads,index.read_text().splitlines())}
    def vectors(mode):
        vec=[]
        for i in range(32):
            r=rows[f'dog_{i:02}_{mode}']
            assert sha(r['feature_path'])==r['feature_sha256']
            vec.append(np.load(r['feature_path'])[31,0].astype(float))
        return np.stack(vec)
    t,s=vectors('text'),vectors('sound')
    def closer(t,s):
        own=np.linalg.norm(t-s,axis=1)
        d=np.linalg.norm(t[:,None]-t[None,:],axis=2)
        return ((d<own[:,None]).sum(1)-1).tolist()
    return dict(euclidean=closer(t,s),cosine=closer(t/np.linalg.norm(t,axis=1,keepdims=True),s/np.linalg.norm(s,axis=1,keepdims=True)))

@torch.inference_mode()
def main():
    report=dict(reverse=reciprocal(),model=MODEL,seed=20261210,torch=torch.__version__,transformers=transformers.__version__,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                snapshot=subprocess.check_output(['nvidia-smi'],text=True),hashes={str(p):sha(p) for p in [__file__,V6/'manifest.jsonl',V6/'features_index.jsonl',V32/'items.json',HERE/'README.md']})
    free,total=torch.cuda.mem_get_info()
    assert free>19.2*1024**3
    torch.cuda.set_per_process_memory_fraction(19*1024**3/total)
    torch.manual_seed(20261210)
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).to("cuda").eval()
    rows={r['sample_id']:r for r in map(json.loads,(V6/'manifest.jsonl').read_text().splitlines())}
    items=json.loads((V32/'items.json').read_text())['test']
    with (HERE/'answers.jsonl').open('x') as dest:
        for k in ['dog_00_sound','dog_11_text','cow_00_sound','control_cow0','control_blank']:
            args={}
            if k.endswith('_sound'):
                path=rows[k]['waveform_path']
                assert sha(path)==rows[k]['source_sha256']
                content='<|audio_bos|><|AUDIO|><|audio_eos|>'
                args=dict(audio=[librosa.load(path,sr=16000)[0]],sampling_rate=16000)
            elif k in rows:
                content=rows[k]['text']
            else:
                content='This is a cow.' if k=='control_cow0' else ''
            for i in [0,1,5]:
                q=items[i][0]
                prompt='<|im_start|>user\n'+content+'\nInput complete. Answer about the animal in the input. '+q+'<|im_end|>\n<|im_start|>assistant\n'
                x=proc(text=prompt,return_tensors='pt',**args).to('cuda')
                y=model.generate(**x,max_new_tokens=64,do_sample=False)
                reply=proc.tokenizer.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True)
                dest.write(json.dumps(dict(sample=k,q=i,question=q,reply=reply))+'\n')
    report['answers_sha']=sha(HERE/'answers.jsonl')
    (HERE/'runtime.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    main()
