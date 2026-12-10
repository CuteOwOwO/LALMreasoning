import json,os,socket,subprocess,sys
from pathlib import Path
import torch
import numpy as np
HERE=Path(__file__).resolve().parent
V76=next(HERE.parent.glob('v076_*'));sys.path.insert(0,str(V76))
from run import V74,V71,ANIMALS,MODES,START,END,Model,write,sha,tasks
from inference import V64

@torch.inference_mode()
def main():
    torch.manual_seed(751210);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=Model()
    write(HERE/'runtime.json',dict(revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e',seed=751210,torch=torch.__version__,
         gpu=os.environ['CUDA_VISIBLE_DEVICES'],host=socket.gethostname(),snapshot=subprocess.check_output(['nvidia-smi'],text=True),
         hashes={str(f):sha(f) for f in (HERE/'measure.py',V76/'run.py',V74/'seeds.npz',V74/'seed_ids.json',V64/'manifest.json')}))
    meta={r['id']:r for r in json.loads((V64/'manifest.json').read_text())}
    ids=json.loads((V74/'seed_ids.json').read_text());archive=np.load(V74/'seeds.npz')
    before,after=[model.emb(torch.tensor(model.ids(s),device='cuda')) for s in (START,END)]
    pos=torch.arange(len(before)+8+len(after),device='cuda')[None,:].expand(3,-1)
    points={};rows={}
    for a in ANIMALS:
        for m,k in ids[a].items():
            e,p,_=model.prefix(meta[k],m)
            x=torch.as_tensor(archive[a+'_'+m],device='cuda',dtype=before.dtype)
            for tag,pref in [('native',(e.float(),p)),('eight',(torch.cat((before,x,after)).float(),pos))]:
                key=f'{tag}/{a}/{m}';points[key]=pref;rows[key]=dict(id=k,animal=a,mode=m,answers={})
    model.net.model.float();model.net.lm_head.float()
    bank={a:tasks(a) for a in ANIMALS}
    keys=list(rows)
    for i in range(0,len(keys),8):
        ks=keys[i:i+8]
        for j in range(11):
            qs=[bank[rows[k]['animal']][j] for k in ks]
            for k,q,z in zip(ks,qs,model.choices([points[k] for k in ks],qs)):
                rows[k]['answers'][q['id']]=z
    write(HERE/'raw.json',rows)
if __name__=='__main__':main()
