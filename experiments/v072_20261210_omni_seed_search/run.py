"""Create and test synthetic eight-token prefixes in a fixed decoder scaffold."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import torch
from scipy.special import softmax
from torch.nn.functional import adaptive_avg_pool1d

HERE=Path(__file__).resolve().parent
V71=next(HERE.parent.glob('v071_*'));sys.path.insert(0,str(V71))
from inference import Model,label,V64,START,END,ANIMALS,MODES,write,sha
V68=next(HERE.parent.glob('v068_*'));sys.path.insert(0,str(V68))
from binding import bank
from design import questions

SCAN=dict(prompt='Which species is indicated by the input: cat, frog, bird, or dog?',stem='The answer is',labels=ANIMALS)
OPEN=['What creature is being represented? Answer using its English name only.',
      'Name the animal you can identify from this material. Give a short answer.']
SEED=721210
METHODS=('mix','off_span','permuted')


def seeds(model,meta,fold,animal):
    seed_data={};ids={}
    for mode in MODES:
        names=json.loads((V71/'raw'/f'{mode}_{fold}.json').read_text())
        r=next((r for r in meta if r['animal']==animal and r['fold']==fold and names[r['id']]['labels']==[animal]*2),None)
        if r is None:continue
        emb,_,mask=model.prefix(r,mode)
        pooled=adaptive_avg_pool1d(emb[mask].float().T.unsqueeze(0),8)[0].T
        seed_data[mode]=pooled.cpu().numpy();ids[mode]=r['id']
    return seed_data,ids


def populations(rng,seeds):
    # Columns form an orthonormal basis for the flattened seed-token matrices.
    names=list(seeds);raw=np.stack(list(seeds.values())).astype('float64')
    flat=raw.reshape(len(raw),-1)
    basis,s,_=np.linalg.svd(flat.T,full_matrices=False)
    basis=basis[:,s>s[0]*1e-10]
    weights=rng.dirichlet([.5]*len(names),128)
    return names,raw,basis,weights


def make_population(rng,raw,basis,weights):
    mix=np.tensordot(weights,raw,axes=(0,0))
    noise=rng.standard_normal(mix.shape)
    noise-= (basis@(basis.T@noise.ravel())).reshape(noise.shape)
    off=mix+(.5*np.linalg.norm(mix)/np.linalg.norm(noise))*noise
    return (mix,off,mix[:,rng.permutation(mix.shape[1])])


def metrics(x,raw,affine):
    flat=x.ravel();seed=raw.reshape(len(raw),-1)
    diff=flat-seed[0]
    residual=diff-affine@(affine.T@diff)
    cos=(seed@flat)/(np.linalg.norm(seed,axis=1)*max(np.linalg.norm(flat),1e-30))
    return dict(nearest_cosine=float(np.max(cos)),relative_off_affine=float(np.linalg.norm(residual)/max(1e-30,np.linalg.norm(flat))))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('fold',type=int,choices=(1,2));fold=p.parse_args().fold
    out=HERE/f'fold{fold}';out.mkdir(exist_ok=True)
    torch.manual_seed(SEED);model=Model()
    meta=json.loads((V64/'manifest.json').read_text())
    write(out/'runtime.json',dict(seed=SEED,fold=fold,host=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e',torch=torch.__version__,
          width=model.emb.weight.shape[1],scan=SCAN,open=OPEN,snapshot=subprocess.check_output(['nvidia-smi'],text=True),
          files={str(f):sha(f) for f in [V64/'manifest.json',V71/'inference.py',V68/'binding.py',HERE/'run.py']+
                 [V71/'raw'/f'{mode}_{fold}.json' for mode in MODES]}))
    def embed(ids):return model.emb(torch.tensor(ids,device='cuda'))
    before,after=embed(model.ids(START)),embed(model.ids(END))
    pos=torch.arange(len(before)+8+len(after),device='cuda')[None,:].expand(3,-1)
    def prefix(candidate):
        x=torch.as_tensor(candidate,device='cuda',dtype=before.dtype)
        return torch.cat((before,x,after)),pos
    for a,animal in enumerate(ANIMALS):
        target=out/(animal+'.json')
        if target.exists():continue
        seed_data,ids=seeds(model,meta,fold,animal)
        assert seed_data
        np.savez_compressed(out/(animal+'_seeds.npz'),**seed_data)
        rng=np.random.default_rng(np.random.SeedSequence([SEED,fold,a]))
        names,raw,basis,weights=populations(rng,seed_data)
        u,s,_=np.linalg.svd((raw[1:]-raw[0]).reshape(len(raw)-1,raw[0].size).T,full_matrices=False) if len(raw)>1 else (np.empty((raw[0].size,0)),np.array([]),None)
        affine=u[:,s>(s[0]*1e-10 if len(s) else 0)]
        records={};points={}
        for i,w in enumerate(weights):
            for method,x in zip(METHODS,make_population(rng,raw,basis,w)):
                k=f'{method}_{i:03}'
                points[k]=x.astype('float32')
                records[k]=dict(method=method,i=i,**metrics(x,raw,affine))
        for j,mode in enumerate(names):
            k='seed_'+mode;points[k]=raw[j].astype('float32');records[k]=dict(method='seed',mode=mode)
        points['zero']=np.zeros_like(raw[0],dtype='float32');records['zero']=dict(method='zero')
        keys=list(points)
        for start in range(0,len(keys),24):
            ks=keys[start:start+24];vals=model.choices([prefix(points[k]) for k in ks],[SCAN]*len(ks))
            for k,ans in zip(ks,vals):
                records[k]['scan']=ans;records[k]['pass']=bool(softmax(ans['logits'])[a]>=.75)
        selection=np.random.default_rng(np.random.SeedSequence([SEED+1,fold,a])).permutation(len(weights))
        verify=[]
        for method in METHODS:
            ks=[f'{method}_{i:03}' for i in selection]
            verify.extend([k for k in ks if records[k]['pass']][:24])
            verify.extend([k for k in ks if not records[k]['pass']][:8])
        verify.extend(k for k in keys if records[k]['method'] in ('seed','zero'))
        tasks=questions()[:2]+[q for q in bank(animal)[2:] if q['id'].startswith('owner_') and int(q['id'].split('_')[1])>=4]
        for start in range(0,len(verify),16):
            ks=verify[start:start+16];prefixes=[prefix(points[k]) for k in ks]
            words=[model.free(prefixes,q) for q in OPEN]
            for j,k in enumerate(ks):
                ans=[ws[j] for ws in words]
                records[k].update(open=ans,labels=[label(y) for y in ans],answers={})
            for q in tasks:
                for k,z in zip(ks,model.choices(prefixes,[q]*len(ks))):records[k]['answers'][q['id']]=z
        write(target,dict(animal=animal,fold=fold,seeds=ids,weights=weights.tolist(),seed_order=names,rank=affine.shape[1],records=records))
        print(animal,len(points),len(verify),flush=True)
if __name__=='__main__':main()
