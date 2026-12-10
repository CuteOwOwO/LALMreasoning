import json, os, socket, subprocess, sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
V71,V72,V74=[next(HERE.parent.glob(f'v{v:03}_*')) for v in (71,72,74)]
sys.path.insert(0,str(V71))
from inference import Model,START,END,ANIMALS,MODES,write,sha
from design import questions
NAMES=[('Anna','Mike'),('Alex','Sara'),('Jane','Mark'),('Lisa','Paul')]

def tasks(animal):
    scan=json.loads((V72/'fold1/runtime.json').read_text())['scan']
    qs=[dict(scan,id='scan')]+questions()[:2]
    pair=ANIMALS[:2] if animal in ANIMALS[:2] else ANIMALS[2:]
    for e,names in enumerate(NAMES):
        p,q=pair[::(-1 if e%2 else 1)]
        for inv in (0,1):
            a,b=names[::(-1 if inv else 1)]
            prompt=(f'There are two pets. {a} owns the {p}. {b} owns the {q}. Who owns the animal represented in the input? '
                    f'Reply with just the name: {names[0]} or {names[1]}.')
            qs.append(dict(id=f'owner_{e}_{inv}',prompt=prompt,stem='',labels=names,gold={p:inv,q:1-inv}))
    return qs

def make_inputs(model):
    archive=np.load(V74/'seeds.npz')
    before,after=[model.emb(torch.tensor(model.ids(s),device='cuda')) for s in (START,END)]
    pos=torch.arange(len(before)+8+len(after),device='cuda')[None,:].expand(3,-1)
    points={};features={}
    for method in ('five_off','natural_off'):
        raw=json.loads((V74/(method+'.json')).read_text())
        modes=raw['modes'];rng=np.random.default_rng(741210)
        w5=rng.dirichlet([.5]*5,64);modes5=list(MODES)
        for i in range(64):
            noise=rng.standard_normal(archive['dog_sound'].shape).ravel()
            rng.permutation(archive['dog_sound'].shape[1])
            w=w5[i,[modes5.index(m) for m in modes]];w/=w.sum()
            for a in ANIMALS:
                k=f'{a}_{i:02}'
                if raw['results'][k]['labels']!=[a,a]:continue
                assert np.array_equal(w,np.array(raw['geometry'][k]['w']))
                seeds=np.stack([archive[a+'_'+m] for m in modes]).astype(float)
                flat=seeds.reshape(len(modes),-1)
                u,s,_=np.linalg.svd(flat.T,full_matrices=False);basis=u[:,s>s[0]*1e-10]
                n=noise-basis@(basis.T@noise)
                mix=np.tensordot(w,seeds,axes=(0,0))
                x=mix+.5*np.linalg.norm(mix)*n.reshape(mix.shape)/np.linalg.norm(n)
                assert abs(np.linalg.norm(x-mix)/np.linalg.norm(mix)-raw['geometry'][k]['relative_move'])<1e-10
                xf=x.ravel();norm=np.linalg.norm(flat,axis=1);energy=w*norm;energy/=energy.sum()
                key=method+'/'+k
                points[key]=(torch.cat((before,torch.as_tensor(x,dtype=before.dtype,device='cuda'),after)).float(),pos)
                features[key]=dict(animal=a,i=i,family=method,method='off_span',cosine=float(np.max(flat@xf/(norm*np.linalg.norm(xf)))),
                    residual=float(np.linalg.norm(n*.5*np.linalg.norm(mix)/np.linalg.norm(n))/np.linalg.norm(x)),
                    weight=[float(w[modes.index(m)]) if m in modes else 0 for m in MODES],
                    energy=[float(energy[modes.index(m)]) if m in modes else 0 for m in MODES])
    for a in ANIMALS:
        for j,t in enumerate(['The animal is a {a}.','This is a {a}.','The source was a {a}.','The example depicts a {a}.']):
            emb,pos,_=model.prefix(dict(phrase=t.format(a=a)),'text')
            key=f'control/{a}_{j}';points[key]=(emb.float(),pos);features[key]=dict(animal=a)
    return points,features

@torch.inference_mode()
def main():
    torch.manual_seed(751210);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=Model();points,features=make_inputs(model)
    model.net.model.float();model.net.lm_head.float()
    write(HERE/'runtime.json',dict(torch=torch.__version__,seed=751210,host=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        snapshot=subprocess.check_output(['nvidia-smi'],text=True),revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e',
        files={str(f):sha(f) for f in [V74/'seeds.npz',V74/'five_off.json',V74/'natural_off.json',HERE/'run.py',V71/'inference.py']}))
    qbank={a:tasks(a) for a in ANIMALS}
    for record in features.values():record['answers']={}
    # Score named controls first. All programs are scored on the panel; analysis selects only eligible controls.
    keys=sorted(points,key=lambda k:not k.startswith('control/'))
    for start in range(0,len(keys),16):
        ks=keys[start:start+16];prefs=[points[k] for k in ks]
        for j in range(11):
            qs=[qbank[features[k]['animal']][j] for k in ks]
            for k,q,z in zip(ks,qs,model.choices(prefs,qs)):features[k]['answers'][q['id']]=z
    write(HERE/'raw.json',features);write(HERE/'tasks.json',qbank)
if __name__=='__main__':main()
