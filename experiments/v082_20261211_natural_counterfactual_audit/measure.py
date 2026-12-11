import argparse
import json
import os
from pathlib import Path
import sys
import socket
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
V81=next(HERE.parent.glob('v081_*'));sys.path.insert(0,str(V81))
from common import bank,KEYS,DESCRIPTIONS,MODES,SEED,REVISION,FREE,sha,write
from measure import Atlas,ensure_gpu_idle,named

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,required=True);ap.add_argument('--shards',type=int,default=3)
    a=ap.parse_args();out=HERE/f'shard{a.shard}';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    resource=ensure_gpu_idle();torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=Atlas();meta=json.loads((V81/'manifest.json').read_text())
    test=[r for r in meta if r['fold']==5];lookup={(r['category'],int(r['id'][-2:])):r for r in test}
    selected=[r for i,r in enumerate(test) if i%a.shards==a.shard]
    # Each counterfactual is a real input from a different dataset category.
    targets={r['id']:lookup[(bank(r['category'])[0]['order'][1],int(r['id'][-2:]))] for r in selected}
    need={r['id']:r for r in [*selected,*targets.values()]}
    cache={}
    for r in need.values():
        for mode in MODES:
            e,p,_=model.prefix(r,mode);cache[r['id'],mode]=(e.cpu(),p.cpu())
    controls={}
    for c in sorted({r['category'] for r in selected}):
        other=bank(c)[0]['order'][1]
        for actual in (c,other):
            for j,t in enumerate(['The event is {}.','This example represents {}.']):
                e,p,_=model.prefix(dict(phrase=t.format(DESCRIPTIONS[actual])),'text')
                controls[f'{c}/{actual}/{j}']=(c,actual,(e.cpu(),p.cpu()))
    # Freeze the captured BF16 prefixes, upgrade only the continuation decoder.
    model.net.model.float();model.net.lm_head.float()
    write(out/'runtime.json',dict(seed=SEED,revision=REVISION,host=socket.gethostname(),
       gpu=os.environ['CUDA_VISIBLE_DEVICES'],resource_before_load=resource,torch=torch.__version__,
       decoder_dtype=str(next(model.net.model.parameters()).dtype),native_prefix_dtype='BF16 values converted exactly to float32',
       hashes={str(p):sha(p) for p in [Path(__file__),HERE/'README.md',V81/'manifest.json',V81/'tasks.json',V81/'measure.py']}))
    def score(items):
        # k, query category, actual category, CPU prefix
        res={}
        for i in range(0,len(items),4):
            batch=items[i:i+4]
            pref=[(e.to('cuda').float(),p.to('cuda')) for _,_,_,(e,p) in batch]
            text=model.free(pref,FREE)
            for (k,q,c,_),s in zip(batch,text):res[k]=dict(query_category=q,category=c,free=s,named=named(s),answers={})
            jobs=[(k,qq,pp) for (k,q,c,_),pp in zip(batch,pref) for qq in bank(q)]
            for start in range(0,len(jobs),8):
                part=jobs[start:start+8]
                for (k,qq,_),v in zip(part,model.choices([p for _,_,p in part],[qq for _,qq,_ in part])):
                    res[k]['answers'][qq['id']]=v
        return res
    control=score([(k,c,actual,p) for k,(c,actual,p) in controls.items()])
    write(out/'controls.json',control)
    t0=time.time();done=0
    for r in selected:
        for mode in MODES:
            path=out/(r['id']+'_'+mode+'.json')
            if path.exists():done+=1;continue
            other=targets[r['id']]
            val=score([(kind,r['category'],actual['category'],cache[actual['id'],mode])
                       for kind,actual in [('original',r),('swapped',other)]])
            write(path,dict(id=r['id'],mode=mode,source=r['source'],other_id=other['id'],other_source=other['source'],raw=val))
            done+=1
        write(out/'progress.json',dict(done=done,total=3*len(selected),elapsed=time.time()-t0,updated=time.time()))
        print(a.shard,done,'/',3*len(selected),'elapsed',time.time()-t0,flush=True)
    write(out/'complete.json',dict(n=done,ended=time.time()))

if __name__=='__main__':main()
