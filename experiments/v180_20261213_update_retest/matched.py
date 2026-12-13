"""Exploratory. Freeze pairs from ordinary behavior before opening update scores."""
from build import ROOT,V81,build,json,sha
from audit81 import write_once
from itertools import combinations
from collections import Counter
import numpy as np
import sys

def select():
    features=json.loads((ROOT/'features.json').read_bytes())
    paths={p.stem:p for p in V81.glob('shard*/*_sound.json')}
    sig={}
    for b in build():
        if b['mode']!='sound':
            continue
        c=b['clips'][0]
        f=features['features'][c['id']]
        if not f['old_free'] or f['old_min']<np.log(9):
            continue
        p=paths[c['id']+'_sound']
        assert sha(p)==features['hashes'][str(p.relative_to(V81))]
        a=json.loads(p.read_bytes())['answers']
        v=np.array([a[k]['logits'] for k in ['r0','r1']])
        dist=np.exp(v-np.logaddexp.reduce(v,axis=1,keepdims=True))
        full=np.array([a['r0']['full'][0],a['r1']['full'][3]])
        odds=np.array([np.log(q/(1-q)) for q in dist[[0,1],[0,3]]])
        sig[c['id']]=(c['category'],dist,full,odds)
    eligible=[]
    for i,j in combinations(sig,2):
        c,p,f,o=sig[i]
        d,q,g,t=sig[j]
        if c!=d:
            continue
        tv=np.abs(p-q).sum(axis=1).max()/2
        delta=max(abs(f-g))
        gap=max(abs(o-t))
        if tv<=.05 and delta<=.05 and gap<=1:
            eligible.append(dict(i=i,j=j,animal=c,tv=float(tv),full=float(delta),gap=float(gap)))
    keep=[]
    seen=set()
    for row in sorted(eligible,key=lambda r:(r['gap'],r['tv'],r['i'],r['j'])):
        if not {row['i'],row['j']}&seen:
            keep.append(row)
            seen.update([row['i'],row['j']])
    print('v081 high, unique name, eligible, disjoint',len(sig),len(eligible),len(keep),Counter(d['animal'] for d in keep))
    write_once('selection.json',dict(n=len(sig),candidates=len(eligible),pairs=keep))
    return keep

def apply(pairs):
    data=json.loads((ROOT/'recordings.json').read_bytes())
    sound={r['id']:r for r in data['fp'] if r['mode']=='sound'}
    out=[]
    for p in pairs:
        a,b=sound[p['i']],sound[p['j']]
        diffs={k:a[k]-b[k] for k in ['AS','BS','CS','Aconflict','Bconflict','Aboth','Bboth']}
        out.append(dict(**p,delta=diffs,recognized=a['Rbase']==b['Rbase']==1,
                        usual=all(r[k]==1 for r in [a,b] for k in ('Abase','Bbase','Rbase')),
                        control=a['Cboth']==b['Cboth']==1))
    stats={}
    for key,group in [('all',out),('recognized',[r for r in out if r['recognized']]),
                      ('ordinary',[r for r in out if r['usual'] and r['control']])]:
        stats[key]=dict(n=len(group))
        for k in ['S','conflict','both']:
            x=[r['delta']['A'+k]*r['delta']['B'+k] for r in group]
            stats[key][k]=dict(same=sum(y>0 for y in x),reverse=sum(y<0 for y in x),tied=x.count(0))
    print(stats)
    write_once('matched.json',dict(stats=stats,pairs=out))

if __name__=='__main__':
    pairs=select()
    if sys.argv[1]=='full':
        apply(pairs)
