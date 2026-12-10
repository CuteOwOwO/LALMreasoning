import argparse
import json
import os
import socket
import subprocess
import time
import numpy as np
import torch
import transformers
from design import HERE, ASSETS, ANIMALS, MODES, SEED, questions, sha, write
from engine import Runner

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('shard',type=int,choices=range(3))
    shard=p.parse_args().shard
    dest=HERE/f'shard{shard}'
    dest.mkdir(exist_ok=True)
    state=subprocess.check_output(['nvidia-smi'],text=True)
    assert torch.cuda.mem_get_info()[0]>15*1024**3
    torch.manual_seed(SEED)
    runner=Runner()
    sources=['run.py','engine.py','design.py','manifest.json','protocol.md']
    hashes={s:sha(HERE/s) for s in sources}
    if (dest/'runtime.json').exists():assert json.loads((dest/'runtime.json').read_text())['hashes']==hashes
    else:write(dest/'runtime.json',dict(hashes=hashes,gpu=state,host=socket.gethostname(),device=os.environ['CUDA_VISIBLE_DEVICES'],
                seed=SEED,torch=torch.__version__,transformers=transformers.__version__,revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e'))
    data=json.loads((HERE/'manifest.json').read_text())
    items=[(r,m) for j,r in enumerate(data) if j%3==shard for m in MODES]
    if shard==0:
        items=[(dict(id='named_'+a,animal=a,phrase='The animal is a '+a+'.'),'text') for a in ANIMALS]+[(dict(id='blank',animal='',phrase=''),m) for m in ('text','silence','white')]+items
    checked=set()
    begin=time.monotonic()
    for i,(row,mode) in enumerate(items):
        name=row['id']+'_'+mode
        file=dest/(name+'.json')
        feature=dest/(name+'.npz')
        if file.exists() and feature.exists():continue
        emb,pos,mask=runner.prefix(row,mode)
        val=runner.score(emb,pos)
        delta=None
        if mode not in checked and row['id']!='blank':
            delta=runner.parity(row,mode,val);checked.add(mode)
        anchor=runner.net.model(inputs_embeds=emb[None],position_ids=pos[:,None],use_cache=False).last_hidden_state[0,-1]
        avg=emb[mask].float().mean(0) if mask.any() else torch.zeros_like(emb[0])
        np.savez_compressed(feature,entry=avg.half().cpu().numpy(),anchor=anchor.half().cpu().numpy())
        write(file,dict(id=name,mode=mode,animal=row['animal'],answers=val,tokens=int(mask.sum()),parity=delta))
        if i%15==0:print(i,len(items),name,round(time.monotonic()-begin),flush=True)
    write(dest/'complete.json',dict(count=len(items),seconds=time.monotonic()-begin,peak=torch.cuda.max_memory_allocated(),
          files={p.name:sha(p) for p in sorted(dest.iterdir()) if p.suffix in ('.json','.npz') and p.name!='complete.json'}))
if __name__=='__main__':main()
