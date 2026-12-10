import argparse
import json
import os
import socket
import subprocess
import time
import torch
from binding import HERE,V64,ANIMALS,BindingRunner
from design import SEED,MODES,sha,write

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('shard',type=int,choices=range(3));p.add_argument('--controls',action='store_true');args=p.parse_args()
    folder=HERE/('controls' if args.controls else f'shard{args.shard}')
    folder.mkdir(exist_ok=True)
    state=subprocess.check_output(['nvidia-smi'],text=True)
    assert torch.cuda.mem_get_info()[0]>13*1024**3
    torch.manual_seed(SEED)
    runner=BindingRunner()
    hashes={str(k):sha(k) for k in (HERE/'run.py',HERE/'binding.py',HERE/'protocol.md',V64/'engine.py',V64/'manifest.json')}
    if (folder/'runtime.json').exists():assert json.loads((folder/'runtime.json').read_text())['hashes']==hashes
    else:write(folder/'runtime.json',dict(hashes=hashes,gpu=state,host=socket.gethostname(),device=os.environ['CUDA_VISIBLE_DEVICES'],seed=SEED,torch=torch.__version__,model_revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e'))
    meta=json.loads((V64/'manifest.json').read_text())
    if args.controls:
        items=[(dict(id=f'named_{a}_{j}',animal=a,phrase=t.format(a=a)),'text') for a in ANIMALS for j,t in enumerate(
            ['The animal is a {a}.','This is a {a}.','The source was a {a}.','The example depicts a {a}.'])]
    else:items=[(r,m) for i,r in enumerate(meta) if i%3==args.shard for m in MODES]
    begin=time.monotonic();animal=None
    for i,(r,m) in enumerate(items):
        if animal!=r['animal']:
            runner.set_bank(r['animal']);animal=r['animal']
        path=folder/(r['id']+'_'+m+'.json')
        if path.exists():continue
        emb,pos,mask=runner.prefix(r,m)
        val=runner.score(emb,pos)
        write(path,dict(tokens=int(mask.sum()),answers=val))
        if i%25==0:print(i,len(items),r['id'],round(time.monotonic()-begin),flush=True)
    write(folder/'complete.json',dict(seconds=time.monotonic()-begin,hashes={p.name:sha(p) for p in sorted(folder.glob('*.json')) if p.name!='complete.json'}))
if __name__=='__main__':main()
