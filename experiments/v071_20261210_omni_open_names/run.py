import json,os,socket,subprocess
import torch
from inference import HERE,V64,Model,label,MODES,write,sha

Q=['What kind of animal does this input refer to? Give only its common English name.',
   'Identify the creature conveyed here. In a word or two, what is it?']
@torch.inference_mode()
def main():
    torch.manual_seed(721210);model=Model()
    meta=json.loads((V64/'manifest.json').read_text())
    write(HERE/'runtime.json',dict(seed=721210,manifest=sha(V64/'manifest.json'),revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e',host=socket.gethostname(),torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],width=model.emb.weight.shape[1],snapshot=subprocess.check_output(['nvidia-smi'],text=True),questions=Q))
    (HERE/'raw').mkdir(exist_ok=True)
    for mode in (*MODES,'blank'):
        for fold in ((1,2,4,5) if mode!='blank' else (0,)):
            out=HERE/'raw'/f'{mode}_{fold}.json'
            if out.exists():continue
            jobs=[(r,mode) for r in meta if r['fold']==fold] if mode!='blank' else [(dict(id=m,animal=None,phrase=''),m) for m in ('text','white','silence')]
            results={}
            for start in range(0,len(jobs),10):
                batch=jobs[start:start+10]
                pref=[model.prefix(r,m)[:2] for r,m in batch]
                answers=[model.free(pref,q) for q in Q]
                for (r,m),words in zip(batch,zip(*answers)):
                    results[r['id']]=dict(animal=r['animal'],answers=words,labels=[label(w) for w in words])
            write(out,results)
            print(mode,fold,len(results),flush=True)
if __name__=='__main__':main()
