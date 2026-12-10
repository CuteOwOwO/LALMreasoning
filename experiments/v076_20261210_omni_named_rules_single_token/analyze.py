from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

HERE=Path(__file__).resolve().parent
V73=next(HERE.parent.glob('v073_*'));sys.path.insert(0,str(V73))
from analyze_rules import predict,load_candidates,ANIMALS,write
from report import matched,point

def margin(record,question):
    vals=record['answers'][question['id']]['logits']
    gold=question['gold'][record['animal']]
    return vals[gold]-vals[1-gold]

def pair_matching(left,right,recs,points):
    if not left or not right:return []
    cost=np.full((len(left),len(right)+len(left)),100.,dtype=float)
    for i,a in enumerate(left):
        for j,b in enumerate(right):
            ok=matched(points[a],points[b]);p=points[a][0];q=points[b][0]
            cost[i,j]=float(np.max(abs(p-q).sum(1)/2)) if ok else 10000.
    ix,js=linear_sum_assignment(cost)
    return [(left[i],right[j]) for i,j in zip(ix,js) if j<len(right) and cost[i,j]<1]

def main():
    raw=json.loads((HERE/'raw.json').read_text());tasks=json.loads((HERE/'tasks.json').read_text())
    Q={a:{q['id']:q for q in qs} for a,qs in tasks.items()}
    controls=[r for k,r in raw.items() if k.startswith('control/')]
    named={}
    for e in range(4):
        val=[margin(r,Q[r['animal']][f'owner_{e}_{inv}']) for r in controls for inv in (0,1)]
        named[e]=float(((np.sign(val)+1)/2).mean())
    gate=[e for e,score in named.items() if score>=.9]
    out=dict(positive_controls=named,gate=gate)
    if len(gate)<2:
        write(HERE/'summary.json',out);return
    qs=[f'owner_{e}_{inv}' for e in gate for inv in (0,1)]
    recs={k:v for k,v in raw.items() if not k.startswith('control/')};points={}
    for k,r in recs.items():
        a=r['animal'];points[k]=point(r,a)
        r['screen_prob']=float(softmax(r['answers']['scan']['logits'])[ANIMALS.index(a)])
        r['rec']=points[k][0][:,ANIMALS.index(a)].tolist()
        ms=[margin(r,Q[a][key]) for key in qs]
        r['owner']=float(((np.sign(ms)+1)/2).mean())
    for name in ('natural_parity','cross_method'):
        dataset=[]
        for a in ANIMALS:
            keys=sorted(k for k,r in recs.items() if r['animal']==a)
            nat=[k for k in keys if recs[k]['family']=='natural_off']
            if name=='natural_parity':
                left=[k for k in nat if recs[k]['i']%2==0];right=[k for k in nat if recs[k]['i']%2==1]
            else:
                left=[k for k in keys if recs[k]['family']=='five_off'];right=nat
            for x,y in pair_matching(left,right,recs,points):
                ms=[[margin(recs[k],Q[a][q]) for k in (x,y)] for q in qs]
                dataset.append(dict(animal=a,keys=[x,y],margins=ms))
        flips=[];robust=[]
        for pair in dataset:
            for q,ms in zip(qs,pair['margins']):
                if ms[0]*ms[1]<0:
                    sample=dict(keys=pair['keys'],animal=pair['animal'],question=Q[pair['animal']][q],margin=ms,
                                rec=[recs[k]['rec'] for k in pair['keys']],
                                accuracy=[recs[k]['owner'] for k in pair['keys']])
                    flips.append(sample)
                    if min(abs(x) for x in ms)>.25:robust.append(sample)
        out[name]=dict(n=len(dataset),animals={a:sum(p['animal']==a for p in dataset) for a in ANIMALS},
            comparisons=len(dataset)*len(qs),flips=len(flips),robust=len(robust),robust_dog=sum(s['animal']=='dog' for s in robust),
            example=next((s for s in robust if s['animal']=='dog'),next(iter(robust),None)),pairs=dataset)
    data,_,_,_,_=load_candidates()
    train=[r for r in data if r.get('named')]
    test=list(recs.values());ys=np.array([r['owner'] for r in test])
    groups=defaultdict(list)
    for j,r in enumerate(test):groups[r['animal']+'/'+r['family']].append(j)
    out['groups']={g:dict(n=len(ix),mean=float(ys[ix].mean()),high=float(ys[ix].max()),low=float(ys[ix].min())) for g,ix in groups.items()}
    out['scores']={}
    for model in ('screen','geometry_screen'):
        yh=predict(train,test,'owner',model)
        selected=[];means=[]
        for g,ix in groups.items():
            ranks=np.argsort(-yh[ix],kind='stable')[:int(np.ceil(len(ix)/4))]
            selected.append(float(ys[np.array(ix)[ranks]].mean()));means.append(ys[ix].mean())
        out['scores'][model]=dict(mse=float(np.mean((yh-ys)**2)),top_equal_group=float(np.mean(selected)),base_equal_group=float(np.mean(means)),
                                predictions=dict(zip(recs,yh.tolist())))
    write(HERE/'summary.json',out)
if __name__=='__main__':main()
