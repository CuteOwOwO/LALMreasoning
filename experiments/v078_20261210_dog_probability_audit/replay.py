"""Replay v074 natural-only prefixes in their original batched order."""
import json
import os
from pathlib import Path
import socket
import sys
import subprocess

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
V71,V74,V76=[next(HERE.parent.glob(f'v{v:03}_*')) for v in (71,74,76)]
sys.path.insert(0,str(V71))
from inference import Model,ANIMALS,MODES,START,END,label,write,sha
from statistics import NormalDist


def batches(model):
    archive=np.load(V74/'seeds.npz')
    modes=['sound','photo']
    raw={a:np.stack([archive[a+'_'+m] for m in modes]).astype(float) for a in ANIMALS}
    basis={}
    for a,v in raw.items():
        u,s,_=np.linalg.svd(v.reshape(len(modes),-1).T,full_matrices=False)
        basis[a]=u[:,s>s[0]*1e-10]
    before,after=[model.emb(torch.tensor(model.ids(s),device='cuda')) for s in (START,END)]
    pos=torch.arange(len(before)+8+len(after),device='cuda')[None,:].expand(3,-1)
    rng=np.random.default_rng(741210)
    weights=rng.dirichlet([.5]*len(MODES),64)
    for start in range(0,64,4):
        out={}
        for i in range(start,start+4):
            w=weights[i,:2].copy();w/=w.sum()
            noise=rng.standard_normal(raw['dog'][0].shape).ravel()
            rng.permutation(raw['dog'].shape[-1])
            for a in ANIMALS:
                mix=np.tensordot(w,raw[a],axes=(0,0));u=basis[a];res=noise-u@(u.T@noise)
                x=mix+.5*np.linalg.norm(mix)*res.reshape(mix.shape)/np.linalg.norm(res)
                out[f'{a}_{i:02}']=(torch.cat((before,torch.as_tensor(x,dtype=before.dtype,device='cuda'),after)),pos)
        yield out


@torch.inference_mode()
def main():
    model=Model()
    old=json.loads((V74/'natural_off.json').read_text())['results']
    prompt=json.loads((V74/'runtime.json').read_text())['questions'][1]
    tail=model.ids(model.suffix(prompt));tok=model.proc.tokenizer
    dog=model.ids('Dog');assert len(dog)==1
    scores={};example=None
    for group in batches(model):
        z=model.step(list(group.values()),[tail]*len(group))
        for (key,prefix),v in zip(group.items(),z):
            pp=v.softmax(0);best=pp.topk(3)
            tokens=[tok.decode([i]) for i in best.indices.tolist()]
            scores[key]=dict(dog=float(pp[dog[0]]),top=list(zip(tokens,best.values.tolist())),
                             prefix_match=old[key]['open'][1].startswith(tokens[0]))
            if key=='dog_02':example=prefix
    assert example is not None
    gen=torch.Generator(device='cuda').manual_seed(781210)
    stop={tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>')};draws=[]
    for _ in range(32):
        seq=[[] for _ in range(16)];ended=set()
        for _ in range(12):
            p=model.step([example]*16,[tail+s for s in seq]).softmax(1)
            tokens=torch.multinomial(p,1,generator=gen).flatten().tolist()
            for i,t in enumerate(tokens):
                if i in ended:continue
                if t in stop:ended.add(i)
                else:seq[i].append(t)
            if len(ended)==16:break
        draws.extend(tok.decode(s,skip_special_tokens=True) for s in seq)
    n=len(draws);success=sum(label(s)=='dog' for s in draws)
    frac=success/n;z=NormalDist().inv_cdf(.975);den=1+z*z/n
    center=(frac+z*z/(2*n))/den;half=z*np.sqrt(frac*(1-frac)/n+z*z/(4*n*n))/den
    record=json.loads((V76/'raw.json').read_text())
    ans=record['natural_off/dog_02']['answers']
    def four(x):
        v=np.array(x['logits']);return float(np.exp(v[0]-np.logaddexp.reduce(v)))
    approved=[k for k in old if k.startswith('dog_') and old[k]['labels']==['dog','dog']]
    def quartiles(keys):return np.quantile([scores[k]['dog'] for k in keys],[0,.25,.5,.75,1]).tolist()
    write(HERE/'scores.json',scores);write(HERE/'samples.json',draws)
    write(HERE/'summary.json',dict(example=scores['dog_02'],question=prompt,sample_dog=success,n=n,wilson=[center-half,center+half],
         approved=len(approved),approved_quantiles=quartiles(approved),all_dog_quantiles=quartiles([k for k in old if k.startswith('dog_')]),
         greedy_first_matches=sum(s['prefix_match'] for s in scores.values()),example_previous=old['dog_02']['open'],
         previous_closed={k:dict(four=four(ans[k]),full=ans[k]['full'][0]) for k in ('scan','r0','r1')},
         seed=781210,proposal_seed=741210,torch=torch.__version__,revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e',
         host=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],snapshot=subprocess.check_output(['nvidia-smi'],text=True),
         hashes={str(f):sha(f) for f in (V74/'seeds.npz',V74/'natural_off.json',V76/'raw.json',V71/'inference.py',HERE/'replay.py')}))
if __name__=='__main__':main()
