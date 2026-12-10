import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
V64=next(HERE.parent.glob('v064_*'))
sys.path.insert(0,str(V64))
from design import ANIMALS, SEED, sha, write, ASSETS
from engine import Runner

ARMS={'identity':(0,0.),'A+15':(0,.15),'A-15':(0,-.15),'A+35':(0,.35),'A-35':(0,-.35),'B+35':(1,.35),'B-35':(1,-.35)}
REF=('dog','cat','frog','bird','canine','feline','amphibian','avian','animal','bark','meow','croak','chirp')
HOLD=('puppy','kitten','toad','sparrow','pet','wing')


def directions(runner,data):
    xs=[];ys=[]
    for i,r in enumerate(data):
        if r['fold']>2:continue
        x=np.load(V64/f'shard{i%3}'/(r['id']+'_sound.npz'))['entry'].astype(float)
        xs.append(x);ys.append(np.eye(4)[ANIMALS.index(r['animal'])])
    X=np.stack(xs)
    W=Ridge(alpha=1.,solver='svd').fit(X,np.stack(ys)).coef_
    def tokens(words):
        ids=sorted({i for w in words for i in runner.ids(' '+w)})
        return runner.emb(torch.tensor(ids,device='cuda')).float().cpu().numpy().astype(float)
    refs=tokens(REF);hold=tokens(HOLD)
    U,s,_=np.linalg.svd(np.vstack((W,refs)).T,full_matrices=False)
    basis=U[:,s>s[0]*1e-9]
    X-=X.mean(0)
    _,s2,v=np.linalg.svd(X-(X@basis)@basis.T,full_matrices=False)
    P=v[:4].T
    assert np.abs(P.T@basis).max()<1e-7
    return dict(P=P, W=W,refs=refs,hold=hold,singular=s2[:4],rank=basis.shape[1])


def turn(x,P,order,angle):
    c=x@P
    d=c.clone()
    for i,j in (((0,1),(2,3)) if order==0 else ((0,2),(1,3))):
        d[:,i]=np.cos(angle)*c[:,i]-np.sin(angle)*c[:,j]
        d[:,j]=np.sin(angle)*c[:,i]+np.cos(angle)*c[:,j]
    return x+(d-c)@P.T


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('shard',type=int,choices=range(3))
    shard=parser.parse_args().shard
    folder=HERE/f'shard{shard}';folder.mkdir(exist_ok=True)
    state=subprocess.check_output(['nvidia-smi'],text=True)
    assert torch.cuda.mem_get_info()[0]>15*1024**3
    torch.manual_seed(SEED)
    runner=Runner();data=json.loads((V64/'manifest.json').read_text())
    basis=directions(runner,data)
    np.savez(folder/'directions.npz',**basis)
    P,W,refs,hold=[torch.tensor(basis[k],device='cuda',dtype=torch.float32) for k in ('P','W','refs','hold')]
    prior=folder/'runtime.json'
    hashes={str(f):sha(f) for f in [HERE/'run.py',HERE/'protocol.md',V64/'engine.py',V64/'design.py',V64/'manifest.json']}
    if prior.exists():assert json.loads(prior.read_text())['hashes']==hashes
    else:write(prior,dict(host=socket.gethostname(),gpu=state,device=os.environ['CUDA_VISIBLE_DEVICES'],hashes=hashes,seed=SEED,torch=torch.__version__,revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e'))
    start=time.monotonic()
    for i,r in enumerate(data):
        if i%3!=shard:continue
        dest=folder/(r['id']+'.json')
        if dest.exists():continue
        emb,pos,mask=runner.prefix(r,'sound')
        x=emb[mask].float()
        orig_norm=x.norm().item()
        fx={};records={}
        for arm,(order,angle) in ARMS.items():
            y=turn(x,P,order,angle);encoded=y.to(emb.dtype).float()
            inv=turn(encoded,P,order,-angle)
            new=emb.clone();new[mask]=encoded.to(emb.dtype)
            d=encoded-x
            def distance_error(t):
                base=torch.cdist(x,t)
                return float(((torch.cdist(encoded,t)-base).abs()/base.clamp_min(1e-6)).max())
            audit=dict(move=float(d.norm())/orig_norm,inverse=float((inv-x).norm())/orig_norm,
                       ref_distance=distance_error(refs),held_distance=distance_error(hold),
                       probe_logit=float((d.mean(0)@W.T).abs().max()),
                       prequant_inverse=float((turn(y,P,order,-angle)-x).norm())/orig_norm)
            records[arm]=dict(tokens=int(mask.sum()),answers=runner.score(new,pos),audit=audit)
            fx[arm]=encoded.mean(0).half().cpu().numpy()
        np.savez_compressed(folder/(r['id']+'.npz'),**fx)
        write(dest,records)
        if i%15==shard:print(i,r['id'],round(time.monotonic()-start),flush=True)
    write(folder/'complete.json',dict(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),hashes={
        p.name:sha(p) for p in sorted(folder.iterdir()) if p.suffix in ('.json','.npz') and p.name!='complete.json'}))
if __name__=='__main__':main()
