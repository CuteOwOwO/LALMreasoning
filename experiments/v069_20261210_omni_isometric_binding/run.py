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


import importlib.util
V65=next(HERE.parent.glob('v065_*'))
V66=next(HERE.parent.glob('v068_*'))
sys.path.insert(0,str(V66))
from binding import BindingRunner
spec=importlib.util.spec_from_file_location("isometric",V65/"run.py")
isometric=importlib.util.module_from_spec(spec)
spec.loader.exec_module(isometric)
directions,turn,ARMS=isometric.directions,isometric.turn,isometric.ARMS


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('shard',type=int,choices=range(3))
    shard=parser.parse_args().shard
    folder=HERE/f'shard{shard}';folder.mkdir(exist_ok=True)
    state=subprocess.check_output(['nvidia-smi'],text=True)
    assert torch.cuda.mem_get_info()[0]>15*1024**3
    torch.manual_seed(SEED)
    runner=BindingRunner();data=json.loads((V64/'manifest.json').read_text())
    basis_file=V65/'frozen_basis.npz'
    assert sha(basis_file)==json.loads((V65/'basis_manifest.json').read_text())['hash']
    basis=dict(np.load(basis_file))
    np.savez(folder/'directions.npz',**basis)
    P,W,refs,hold=[torch.tensor(basis[k],device='cuda',dtype=torch.float32) for k in ('P','W','refs','hold')]
    prior=folder/'runtime.json'
    hashes={str(f):sha(f) for f in [HERE/'run.py',HERE/'protocol.md',V65/'run.py',basis_file,V66/'binding.py',V64/'engine.py',V64/'design.py',V64/'manifest.json']}
    if prior.exists():assert json.loads(prior.read_text())['hashes']==hashes
    else:write(prior,dict(host=socket.gethostname(),gpu=state,device=os.environ['CUDA_VISIBLE_DEVICES'],hashes=hashes,seed=SEED,torch=torch.__version__,revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e'))
    start=time.monotonic()
    for i,r in enumerate(data):
        if i%3!=shard:continue
        dest=folder/(r['id']+'.json')
        if dest.exists():continue
        runner.set_bank(r['animal'])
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
