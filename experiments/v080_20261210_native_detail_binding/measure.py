import json, os, socket, subprocess, sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
V71=next(HERE.parent.glob('v071_*'));sys.path.insert(0,str(V71))
from inference import Model,ANIMALS,V64,write,sha,label
from design import questions
NAMES=[('Kate','Steve'),('Tony','Peter'),('David','Ben'),('Joe','James')]
FREE='In one word, which species does this example bring to mind?'
SCALES=(1.,.5,.25,0.)

def question_bank(animal):
    qs=questions()[:2]
    pair=ANIMALS[:2] if animal in ANIMALS[:2] else ANIMALS[2:]
    for e,names in enumerate(NAMES):
        p,q=pair[::(-1 if e%2 else 1)]
        for inv in (0,1):
            a,b=names[::(-1 if inv else 1)]
            prompt=(f'There are two pets. {a} owns the {p}. {b} owns the {q}. Who owns the animal represented in the input? '
                    f'Reply with just the name: {names[0]} or {names[1]}.')
            qs.append(dict(id=f'owner_{e}_{inv}',prompt=prompt,stem='',labels=names,gold={p:inv,q:1-inv}))
    return qs

def projection(x):
    return torch.cat([b.mean(0,keepdim=True).expand_as(b) for b in x.tensor_split(8)])

@torch.inference_mode()
def main():
    model=Model();torch.manual_seed(801210)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    meta=json.loads((V64/'manifest.json').read_text())
    selected=[r for r in meta if r['fold']>=4 or (r['fold']==1 and int(r['id'][-2:])<2)]
    assert len(selected)==72
    sets=[{(r['animal'],r['source']) for r in selected if (r['fold']==1)==dev} for dev in (True,False)]
    assert not sets[0]&sets[1]
    ps={r['id']:model.prefix(r,'sound') for r in selected}
    controls={}
    for a in ANIMALS:
        for j,t in enumerate(['The animal is a {}.','This is a {}.','The source was a {}.','The example depicts a {}.']):
            e,p,_=model.prefix(dict(phrase=t.format(a)),'text')
            controls[f'named/{a}/{j}']=(a,(e.float(),p))
    blank,pos,_=model.prefix({},'silence')
    model.net.model.float();model.net.lm_head.float()
    qb={a:question_bank(a) for a in ANIMALS}
    write(HERE/'tasks.json',qb)
    write(HERE/'runtime.json',dict(seed=801210,revision='f75b40e3da2003cdd6e1829b1f420ca70797c34e',torch=torch.__version__,
          host=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],snapshot=subprocess.check_output(['nvidia-smi'],text=True),
          hashes={str(p):sha(p) for p in [HERE/'measure.py',V64/'manifest.json',V64/'engine.py',V71/'inference.py']}))
    def score(points):
        result={}
        for i in range(0,len(points),8):
            keys=list(points)[i:i+8];pref=[points[k][1] for k in keys]
            free=model.free(pref,FREE)
            for k,s in zip(keys,free):result[k]=dict(free=s,named=label(s),answers={})
            for j in range(10):
                qs=[qb[points[k][0]][j] for k in keys]
                for k,q,out in zip(keys,qs,model.choices(pref,qs)):result[k]['answers'][q['id']]=out
        return result
    named=score(controls);write(HERE/'controls.json',named)
    accepted=[]
    for e in range(4):
        correct=[]
        for k,row in named.items():
            a=controls[k][0]
            for q in qb[a][2+e*2:4+e*2]:
                x=row['answers'][q['id']]['logits'];g=q['gold'][a]
                correct.append((x[g]>x[1-g])+.5*(x[g]==x[1-g]))
        if sum(correct)/len(correct)>=.9:accepted.append(e)
    write(HERE/'gate.json',accepted)
    if len(accepted)<2:return
    aux={'silence/'+a:(a,(blank.float(),pos)) for a in ANIMALS}
    for r in selected:
        if r['fold']==1 or r['id'].endswith('_24'):
            e,p,_=ps[r['id']];aux[r['id']]=(r['animal'],(e.float(),p))
    write(HERE/'aux.json',score(aux))
    for scale in SCALES:
        pts={};audit={}
        for r in selected:
            if r['fold']<4:continue
            k=r['id'];e,p,m=ps[k];x=e[m].float();avg=projection(x)
            y=x if scale==1 else avg+scale*(x-avg)
            new=e.float().clone();new[m]=y
            assert torch.equal(new[~m],e[~m].float())
            inv=None
            if scale:
                center=projection(new[m]);restored=center+(new[m]-center)/scale
                inv=float((restored-x).norm()/x.norm())
            audit[k]=dict(inverse=inv,move=float((y-x).norm()/x.norm()),tokens=len(x))
            pts[k]=(r['animal'],(new,p))
        val=score(pts);write(HERE/f'scale_{scale:g}.json',dict(raw=val,audit=audit))
        print(scale,len(val),flush=True)
if __name__=='__main__':main()
