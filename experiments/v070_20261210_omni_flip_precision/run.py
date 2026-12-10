"""Repeat every strictly matched held-out owner flip with the decoder in full FP32."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V64, V65, V68, V69 = [next(HERE.parent.glob(f'v{v:03}_*')) for v in (64,65,68,69)]
sys.path.insert(0,str(V69))
from run import ARMS, turn
from binding import BindingRunner, gate
from design import ANIMALS, SEED, sha, write
from evaluation import evaluator


def matched(v, x, y, animal):
    p, ok, h, l = v.point(x,animal)
    q, ok2, h2, l2 = v.point(y,animal)
    return bool(ok and ok2 and np.max(abs(p-q).sum(1)/2)<=.05
                and max(abs(h-h2))<=.05 and max(abs(l-l2))<=1)


def margins(records, arm, key):
    return [float(np.diff(records[name]['answers'][key]['logits'])[0]) for name in ('identity',arm)]


def get_cases(meta,v):
    programs, _ = gate(False)
    questions = [f'owner_{e}_{i}' for e in programs['owner'] if e>=4 for i in (0,1)]
    grouped = {}
    for i,r in enumerate(meta):
        if r['fold']<4:
            continue
        data = json.loads((V69/f'shard{i%3}'/(r['id']+'.json')).read_text())
        for arm in list(ARMS)[1:]:
            if not matched(v,data['identity'],data[arm],r['animal']):
                continue
            flips, same = [], []
            for key in questions:
                m = margins(data,arm,key)
                if m[0]*m[1] < 0:
                    flips.append(dict(key=key,bf16=m,flip=True))
                elif m[0]*m[1] > 0:
                    same.append(dict(key=key,bf16=m,flip=False))
            if flips:
                grouped.setdefault(r['id'],{})[arm] = flips+same[:1]
    return grouped, questions


@torch.inference_mode()
def main():
    assert all((V69/f'shard{s}/complete.json').is_file() for s in range(3))
    v = evaluator(False)
    meta = json.loads((V64/'manifest.json').read_text())
    cases, keys = get_cases(meta,v)
    write(HERE/'comparisons.json', cases)
    if not cases:
        write(HERE/'results.json',{})
        return
    state = subprocess.check_output(['nvidia-smi'],text=True)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net = BindingRunner()
    selected = [r for r in meta if r['id'] in cases]
    prefixes = {r['id']:tuple(t.cpu() for t in net.prefix(r,'sound')) for r in selected}
    basis = V65/'frozen_basis.npz'
    assert sha(basis)==json.loads((V65/'basis_manifest.json').read_text())['hash']
    P = torch.tensor(np.load(basis)['P'],device='cuda',dtype=torch.float32)
    net.net.model.float()
    net.net.lm_head.float()
    assert net.net.model.dtype==torch.float32 and net.net.lm_head.weight.dtype==torch.float32
    write(HERE/'runtime.json',dict(seed=SEED,gpu=state,host=socket.gethostname(),torch=torch.__version__,
          device=os.environ['CUDA_VISIBLE_DEVICES'],revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e',
          files={str(p):sha(p) for p in (HERE/'run.py',V64/'manifest.json',V69/'run.py',V68/'binding.py',basis)}))
    result={}
    mean_drift={}
    indices_by_id={r["id"]:i for i,r in enumerate(meta)}
    for r in selected:
        id_=r['id']
        emb,pos,mask=[t.cuda() for t in prefixes[id_]]
        net.set_bank(r['animal'])
        indices=[i for i,q in enumerate(net.qs) if q['id'] in ['r0','r1']+keys]
        net.tokens,net.labels,net.qs=([items[i] for i in indices] for items in (net.tokens,net.labels,net.qs))
        rows={}
        original_means=np.load(V69/f'shard{indices_by_id[id_]%3}'/(id_+'.npz'))
        mean_drift[id_]={}
        for arm in ['identity']+list(cases[id_]):
            new=emb.clone()
            new[mask]=turn(emb[mask].float(),P,*ARMS[arm]).to(emb.dtype)
            actual=new[mask].float().mean(0).half().cpu().numpy().astype(float)
            mean_drift[id_][arm]=float(np.max(abs(actual-original_means[arm].astype(float))))
            rows[arm]=dict(answers=net.score(new.float(),pos))
        result[id_]=rows
    write(HERE/'prefix_check.json',mean_drift)
    write(HERE/'results.json',result)

if __name__=='__main__':
    main()
