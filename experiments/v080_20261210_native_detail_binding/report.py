import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
V72=next(HERE.parent.glob('v072_*'));sys.path.insert(0,str(V72))
from report import ANIMALS,matched,point,V64,write,sha

def read(path):
    return json.loads(path.read_text())

def margin_array(raw,meta,bank,gate):
    out=[]
    for row in meta:
        a=row['animal'];answers=raw[row['id']]['answers']
        by_name=[]
        for e in gate:
            pair=[]
            for inv in (0,1):
                k=f'owner_{e}_{inv}';q=bank[a][k]
                g=q['gold'][a];v=answers[k]['logits']
                pair.append(v[g]-v[1-g])
            by_name.append(pair)
        out.append(by_name)
    return np.asarray(out)

def resample(diff,meta,keep):
    # Equal species, source-cluster resampling within species, crossed with names.
    rng=np.random.default_rng(801210);draws=5000;stats=[];means=[]
    for a in ANIMALS:
        ii=[i for i,r in enumerate(meta) if r['animal']==a and keep[i]]
        if not ii:return None
        sources=sorted({meta[i]['source'] for i in ii})
        groups=[[i for i in ii if meta[i]['source']==s] for s in sources]
        w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=draws)
        sums=np.stack([diff[ix].sum(0) for ix in groups])
        stats.append(w@sums/(w@np.array([len(ix) for ix in groups]))[:,None])
        means.append(diff[ii].mean())
    members=np.mean(stats,axis=0);p=rng.integers(members.shape[1],size=members.shape)
    ci=np.quantile(np.take_along_axis(members,p,axis=1).mean(1),[.025,.975])
    return dict(delta=np.mean(means).item(),ci95=ci.tolist())

def main():
    allmeta=read(V64/'manifest.json');meta=[r for r in allmeta if r['fold']>=4]
    bank={a:{q['id']:q for q in qs} for a,qs in read(HERE/'tasks.json').items()}
    gate=read(HERE/'gate.json');assert len(gate)>=2
    plain=read(HERE/'controls.json');aux=read(HERE/'aux.json')
    def get_aux(keys,a_fn,data):
        pseudo=[dict(id=k,animal=a_fn(k)) for k in keys]
        m=margin_array(data,pseudo,bank,gate)
        return dict(n=len(keys),D=float(m.mean()),acc=float(((np.sign(m)+1)/2).mean()),free=[data[k]['free'] for k in keys])
    out=dict(gate=gate,n=len(meta),sources=len({r['source'] for r in meta}),
             named_control=get_aux(list(plain),lambda k:k.split('/')[1],plain),
             silence=get_aux([k for k in aux if k.startswith('silence/')],lambda k:k.split('/')[1],aux),
             dev=get_aux([r['id'] for r in allmeta if r['fold']==1 and r['id'] in aux],lambda k:k.split('_')[0],aux),scales={})
    base=read(HERE/'scale_1.json')['raw'];M=margin_array(base,meta,bank,gate)
    free_ok=lambda r,a:r['named']==a
    repeat=[r['id'] for r in meta if r['id'] in aux]
    out['identity_repeat']=dict(n=len(repeat),free_equal=sum(base[k]['free']==aux[k]['free'] for k in repeat),
        max_logit_diff=max(abs(x-y) for k in repeat for q,z in base[k]['answers'].items() for x,y in zip(z['logits'],aux[k]['answers'][q]['logits'])))
    for t in ('1','0.5','0.25','0'):
        f=read(HERE/f'scale_{t}.json');raw=f['raw'];audit=f['audit']
        assert set(raw)==set(base) and len(raw)==64
        m=margin_array(raw,meta,bank,gate);correct=(np.sign(m)+1)/2
        named=[];strict=[];rec_ok=[];probs=[]
        for r in meta:
            a,k=r['animal'],r['id'];p=point(raw[k],a)
            named.append(free_ok(raw[k],a));rec_ok.append(p[1]);probs.append(p[0][:,ANIMALS.index(a)].tolist())
            strict.append(bool(named[-1] and free_ok(base[k],a) and matched(p,point(base[k],a))))
        keep=np.array(strict);by_animal={};four=[]
        for a in ANIMALS:
            ii=[i for i,r in enumerate(meta) if r['animal']==a]
            by_animal[a]=dict(n=len(ii),named=int(np.array(named)[ii].sum()),strict=int(keep[ii].sum()),
                              accuracy=float(correct[ii].mean()),D=float(m[ii].mean()),prob=np.mean(np.array(probs)[ii],0).tolist())
        for left,right in (ANIMALS[:2],ANIMALS[2:]):
            ids=lambda a:sorted([i for i,r in enumerate(meta) if r['animal']==a],key=lambda i:(meta[i]['fold'],meta[i]['id']))
            four.extend((m[ids(left)].min(2)>0)&(m[ids(right)].min(2)>0))
        d=(m-M).mean(2);da=(correct-(np.sign(M)+1)/2).mean(2)
        out['scales'][t]=dict(D=float(m.mean()),accuracy=float(correct.mean()),named=sum(named),recognized=int(sum(rec_ok)),
            strict=int(keep.sum()),strict_sources=len({r['source'] for r,b in zip(meta,keep) if b}),by_animal=by_animal,
            four_cells=float(np.mean(four)),delta_all=resample(d,meta,np.ones(len(meta),bool)),
            delta_strict=resample(d,meta,keep),accuracy_delta=resample(da,meta,np.ones(len(meta),bool)),
            strict_accuracy_delta=resample(da,meta,keep),strict_ids=[r['id'] for r,b in zip(meta,keep) if b],
            max_inverse=max((z['inverse'] for z in audit.values() if z['inverse'] is not None),default=None),
            median_move=float(np.median([z['move'] for z in audit.values()])))
    out['hashes']={p.name:sha(p) for p in HERE.glob('*.json') if p.name!='summary.json'}
    write(HERE/'summary.json',out)
if __name__=='__main__':main()
