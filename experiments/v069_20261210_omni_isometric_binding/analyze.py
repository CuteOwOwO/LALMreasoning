import json
import sys
import importlib.util
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
V64,V65,V66=(next(HERE.parent.glob(k+'_*')) for k in ('v064','v065','v068'))
sys.path.insert(0,str(V66))
from evaluation import evaluator,control_report
from binding import ANIMALS
from design import write,sha,SEED

def intervals(delta,meta):
    rng=np.random.default_rng(SEED)
    groups=[]
    for a in ANIMALS:
        sources=sorted(set(r['source'] for r in meta if r['animal']==a))
        groups.append([np.array([i for i,r in enumerate(meta) if r['animal']==a and r['source']==s]) for s in sources])
    draws=[]
    for _ in range(5000):
        ix=np.concatenate([g[j] for g in groups for j in rng.integers(len(g),size=len(g))])
        ps=rng.integers(delta.shape[1],size=delta.shape[1])
        draws.append(delta[ix][:,ps].mean())
    return np.quantile(draws,[.00625,.99375]).tolist()


def main():
    v=evaluator(False);meta,_,_,_,_=v.load()
    data={};rep={};audit={};parity=[];strict={};moves=[];ranks=[]
    arms=('identity','A+15','A-15','A+35','A-35','B+35','B-35')
    for s in range(3):
        d=HERE/f'shard{s}'
        idx=json.loads((d/'complete.json').read_text())['hashes']
        assert all(sha(d/k)==h for k,h in idx.items())
        ranks.append(np.load(d/'directions.npz')['rank'].item())
    for i,r in enumerate(meta):
        d=HERE/f'shard{i%3}';id_=r['id']
        z=json.loads((d/(id_+'.json')).read_text());x=np.load(d/(id_+'.npz'))
        natural=json.loads((V66/f'shard{i%3}'/(id_+'_sound.json')).read_text())
        for k,ans in natural['answers'].items():
            parity.append(float(np.max(abs(np.array(ans['logits'])-z['identity']['answers'][k]['logits']))))
        p,ok,h,l=v.point(z['identity'],r['animal'])
        for m in arms:
            data[i,m]=z[m];rep[i,m]=x[m].astype(float)
            audit.setdefault(m,[]).append(z[m]['audit'])
            q,ok2,h2,l2=v.point(z[m],r['animal'])
            strict[i,m]=bool(ok and ok2 and np.max(abs(p-q).sum(1)/2)<=.05 and max(abs(h-h2))<=.05 and max(abs(l-l2))<=1)
        moves.append(abs(z['A+35']['audit']['move']-z['B+35']['audit']['move']))
    test=[i for i,r in enumerate(meta) if r['fold']>=4]
    out=dict(ranks=ranks,identity_drift=max(parity),same_angle_displacement_max_abs=max(moves),
             matched={a:sum(sum(strict[i,m] for m in arms[1:])>=2 for i in test if meta[i]['animal']==a) for a in ANIMALS},
             audit={m:{k:[float(np.median([r[k] for r in zs])),float(max(r[k] for r in zs))] for k in zs[0]} for m,zs in audit.items()})
    for proc,corrected in [('native',False),('counterfactual',True)]:
        v=evaluator(corrected);g,held=control_report(corrected)
        selectors=v.select(meta,data,rep,arms,g)
        sub=out[proc]=dict(gate=g,held_named_controls=held,selector=selectors,arm_matches={})
        for m in arms:
            ix=[i for i in test if strict[i,m]];result=sub['arm_matches'][m]=dict(n=len(ix))
            for f in v.FAMILIES:
                ps=[e for e in g[f] if e>=4]
                if ix and ps:
                    effect=np.array([v.values(data[i,m],meta[i]['animal'],f,ps)-v.values(data[i,'identity'],meta[i]['animal'],f,ps) for i in ix])
                    result[f]=dict(delta=float(effect.mean()),win=int((effect>0).sum()),loss=int((effect<0).sum()),tie=int((effect==0).sum()))
        for f,obj in selectors.items():
            if 'picks' not in obj:continue
            ps=obj['hold']
            z=np.array([[v.values(data[i,m],meta[i]['animal'],f,ps) for m in arms] for i in test])
            picked=obj['picks']['ridge_entry']
            selected=np.array([z[j,arms.index(m)] for j,m in enumerate(picked)])
            fixed=z[:,arms.index(obj['fixed'])]
            keep=[j for j,(i,m) in enumerate(zip(test,picked)) if strict[i,m] and strict[i,obj['fixed']]]
            obj.update(oracle=float(z.mean(2).max(1).mean()),all_tied=int((np.ptp(z.mean(2),axis=1)==0).sum()),
                simultaneous_fixed=intervals(selected-fixed,[meta[i] for i in test]),simultaneous_identity=intervals(selected-z[:,0],[meta[i] for i in test]),
                strict_comparison=dict(n=len(keep),selected=float(selected[keep].mean()) if keep else None,identity=float(z[keep,0].mean()) if keep else None,
                                      fixed=float(fixed[keep].mean()) if keep else None))
    write(HERE/'summary.json',out)
if __name__=='__main__':main()
