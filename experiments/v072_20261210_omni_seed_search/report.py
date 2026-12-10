import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
HERE=Path(__file__).resolve().parent
V68=next(HERE.parent.glob('v068_*'));sys.path.insert(0,str(V68))
from binding import bank,V64,ANIMALS,values
from design import MODES,write,sha
from analyze import point
METHODS=('mix','off_span','permuted')

def matched(p,q):
    x,ok,h,l=p;y,ok2,h2,l2=q
    return bool(ok and ok2 and np.max(abs(x-y).sum(1)/2)<=.05 and max(abs(h-h2))<=.05 and max(abs(l-l2))<=1)

def load_candidates():
    rows=[];controls=[];matches=[];hashes={};banks={}
    for fold in (1,2):
        for a in ANIMALS:
            source=HERE/f'fold{fold}'/(a+'.json')
            data=json.loads(source.read_text());hashes[str(source.relative_to(HERE))]=sha(source)
            seed_path=source.with_name(a+'_seeds.npz')
            hashes[str(seed_path.relative_to(HERE))]=sha(seed_path)
            seed_data=np.load(seed_path)
            names=data['seed_order'];norm=np.array([np.linalg.norm(seed_data[n]) for n in names])
            banks[f'{fold}/{a}']=data['seeds']
            counts=Counter((r['method'],r['pass']) for r in data['records'].values())
            audited=Counter((r['method'],r['pass']) for r in data['records'].values() if 'open' in r)
            for k,r in data['records'].items():
                base=dict(fold=fold,animal=a,key=k,method=r['method'],passed=r['pass'],
                        screen_prob=float(softmax(r['scan']['logits'])[ANIMALS.index(a)]))
                if 'open' in r:
                    ok=r['labels']==[a,a];probs=point(r,a)[0][:,ANIMALS.index(a)].tolist()
                    owner=float(values(r,a,'owner',range(4,8)).mean())
                    base.update(named=ok,rec=probs,owner=owner,open=r['open'],labels=r['labels'],wt=counts[r['method'],r['pass']]/audited[r['method'],r['pass']])
                if r['method'] not in METHODS:
                    controls.append(dict(base,mode=r.get('mode')));continue
                w=np.array(data['weights'][r['i']])
                energy=w*norm;energy/=energy.sum()
                base.update(weight=[w[names.index(m)] if m in names else 0 for m in MODES],
                      energy=[energy[names.index(m)] if m in names else 0 for m in MODES],
                      cosine=r['nearest_cosine'],residual=r['relative_off_affine'])
                rows.append(base)
            qs={q['id']:q for q in bank(a)}
            for i in range(128):
                x,y=[data['records'][f'{m}_{i:03}'] for m in METHODS[:2]]
                if not all(r.get('labels')==[a,a] for r in (x,y)):continue
                strict=matched(point(x,a),point(y,a));d=[]
                for k,q in qs.items():
                    if not k.startswith('owner_') or int(k.split('_')[1])<4:continue
                    z=[float(np.diff(r['answers'][k]['logits'])[0])*(-1)**(1-q['gold'][a]) for r in (x,y)]
                    d.append(dict(key=k,gold_margin=z))
                matches.append(dict(fold=fold,animal=a,i=i,strict=strict,decisions=d))
    return rows,controls,matches,hashes,banks

def summarize(rows):
    checked=[r for r in rows if 'named' in r]
    confirmed=[r for r in checked if r['named']]
    return dict(n=len(rows),scan=sum(r['passed'] for r in rows),sample=len(checked),named=len(confirmed),
                hit_estimate=sum(r['wt']*r['named'] for r in checked)/len(rows),
                sample_passed=sum(r['passed'] for r in checked),
                named_after_screen=sum(r['passed'] for r in confirmed),
                named_among_misses=sum(not r['passed'] for r in confirmed),
                nearest_cosine_range=[min(r['cosine'] for r in confirmed),max(r['cosine'] for r in confirmed)] if confirmed else None)

def main():
    rows,controls,matches,hashes,banks=load_candidates()
    by_method={m:summarize([r for r in rows if r['method']==m]) for m in METHODS}
    detail={f'{f}/{a}/{m}':summarize([r for r in rows if r['method']==m and r['fold']==f and r['animal']==a])
            for f in (1,2) for a in ANIMALS for m in METHODS}
    strict=[r for r in matches if r['strict']]
    flips=[dict(fold=r['fold'],animal=r['animal'],i=r['i'],**d) for r in strict for d in r['decisions'] if np.prod(d['gold_margin'])<0]
    scores=np.array([[d['gold_margin'] for d in r['decisions']] for r in strict])
    named=[r for r in rows if r.get('named') and r['method']=='off_span' and r['animal']=='dog']
    ex=min(named,key=lambda r:r['cosine']) if named else None
    confusion={m:{a:{label:sum(r['wt'] for r in rows if r['method']==m and r['animal']==a and r.get('labels')==[label,label])/256 for label in ANIMALS} for a in ANIMALS} for m in METHODS}
    out=dict(confusion=confusion,methods=by_method,detail=detail,banks=banks,controls=controls,pairs_named=len(matches),pairs_strict=len(strict),
             pair_scores=((1+np.sign(scores))/2).mean(axis=(0,1)).tolist() if strict else [],
             flips=flips,example_named_dog=ex,hashes=hashes)
    write(HERE/'summary.json',out)
    write(HERE/'matched.json',matches)
if __name__=='__main__':main()
