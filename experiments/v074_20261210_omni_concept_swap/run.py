import json,os,socket,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool1d
HERE=Path(__file__).resolve().parent
V71=next(HERE.parent.glob('v071_*'));sys.path.insert(0,str(V71))
from inference import Model,label,ANIMALS,MODES,START,END,V64,write,sha
SEED_Q=json.loads((V71/'runtime.json').read_text())['questions']
Q=['Describe what this example conveys in a few English words.',
   'In one word, which species does this example bring to mind?']
METHODS=('five_off','natural_off','permuted')
SEED=741210

def verify(model,keys,points,seen):
    result={}
    for i in range(0,len(keys),16):
        block=keys[i:i+16];pref=[points[k] for k in block]
        responses=[model.free(pref,q) for q in seen]
        for k,words in zip(block,zip(*responses)):
            result[k]=dict(open=words,labels=[label(w) for w in words])
    return result

@torch.inference_mode()
def main():
    model=Model();torch.manual_seed(SEED)
    meta=[r for r in json.loads((V64/'manifest.json').read_text()) if r['fold']==3]
    write(HERE/'runtime.json',dict(seed=SEED,host=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e',torch=torch.__version__,manifest=sha(V64/'manifest.json'),
          code=sha(HERE/'run.py'),inference=sha(V71/'inference.py'),questions=Q,snapshot=subprocess.check_output(['nvidia-smi'],text=True)))
    names={a:{} for a in ANIMALS};seeds={a:{} for a in ANIMALS};audit={}
    for m in MODES:
        pref={r['id']:model.prefix(r,m) for r in meta}
        audit[m]=verify(model,list(pref),{k:v[:2] for k,v in pref.items()},SEED_Q)
        for a in ANIMALS:
            k=next((r['id'] for r in meta if r['animal']==a and audit[m][r['id']]['labels']==[a,a]),None)
            if k is None:continue
            x,_,mask=pref[k]
            seeds[a][m]=adaptive_avg_pool1d(x[mask].float().T.unsqueeze(0),8)[0].T.cpu().numpy()
            names[a][m]=k
    write(HERE/'seed_naming.json',audit);write(HERE/'seed_ids.json',names)
    np.savez_compressed(HERE/'seeds.npz',**{a+'_'+m:x for a,ms in seeds.items() for m,x in ms.items()})
    modes=[m for m in MODES if all(m in seeds[a] for a in ANIMALS)]
    assert 'sound' in modes and 'photo' in modes
    before,after=[model.emb(torch.tensor(model.ids(s),device='cuda')) for s in (START,END)]
    pos=torch.arange(len(before)+8+len(after),device='cuda')[None,:].expand(3,-1)
    def pre(x):
        return torch.cat((before,torch.as_tensor(x,dtype=before.dtype,device='cuda'),after)),pos
    controls={'zero':pre(np.zeros_like(seeds['dog']['sound']))}
    controls.update({a+'_'+m:pre(x) for a,ms in seeds.items() for m,x in ms.items()})
    write(HERE/'controls.json',verify(model,list(controls),controls,Q))
    for method in METHODS:
        ms=['sound','photo'] if method=='natural_off' else modes
        raw={a:np.stack([seeds[a][m] for m in ms]).astype(float) for a in ANIMALS}
        bases={}
        for a in ANIMALS:
            u,s,_=np.linalg.svd(raw[a].reshape(len(ms),-1).T,full_matrices=False)
            bases[a]=u[:,s>s[0]*1e-10]
        # Fresh, common weights across animals. Natural weights renormalize two columns.
        rng=np.random.default_rng(SEED);weights=rng.dirichlet([.5]*len(modes),64)
        results={};info={}
        for start in range(0,64,4):
            pts={}
            for i in range(start,start+4):
                w=weights[i,[modes.index(m) for m in ms]];w/=w.sum()
                noise=rng.standard_normal(raw['dog'][0].shape).ravel()
                perm=rng.permutation(raw['dog'].shape[-1])
                for a in ANIMALS:
                    mix=np.tensordot(w,raw[a],axes=(0,0));basis=bases[a]
                    if method=='permuted':x=mix[:,perm]
                    else:
                        n=noise-basis@(basis.T@noise)
                        x=mix+.5*np.linalg.norm(mix)*n.reshape(mix.shape)/np.linalg.norm(n)
                    k=f'{a}_{i:02}';pts[k]=pre(x)
                    info[k]=dict(w=w.tolist(),relative_move=float(np.linalg.norm(x-mix)/np.linalg.norm(mix)))
            results.update(verify(model,list(pts),pts,Q))
        write(HERE/(method+'.json'),dict(modes=ms,results=results,geometry=info))
        print(method,len(results),flush=True)
if __name__=='__main__':main()
