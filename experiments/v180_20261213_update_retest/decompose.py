"""Post hoc. Split the covariance of the two sensitivities into four terms."""
from stats import ROOT, json, BASE, vec, grouping, partial, corr, describe, write_once, np
rows=[r for r in json.loads((ROOT/'recordings.json').read_bytes())['fp'] if r['mode']=='sound']
g=grouping(rows)
result={}
for r in rows:
    for k in 'AB':
        # Moving toward the reassigned answer relative to the unassigned prompt.
        r[k+'against']=r[k+'conflictmargin']+r[k+'0']
        r[k+'with']=r[k+'agreemargin']-r[k+'0']
        assert abs(r[k+'against']+r[k+'with']-2*r[k+'S'])<1e-6
for key,ctrl in [('raw',[]),('adjusted',BASE)]:
    terms={}
    for first in ('agree','conflict'):
        for second in ('agree','conflict'):
            z=np.stack([vec(rows,k) for k in ['A'+first+'margin','B'+second+'margin',*ctrl]])
            a,b=partial(z,g)
            terms[first+'_'+second]=dict(r=corr(a,b),term=float(a@b/(4*len(a))))
    x,y=partial(np.stack([vec(rows,k) for k in ['AS','BS',*ctrl]]),g)
    cov=float(x@y/len(x))
    assert abs(sum(t['term'] for t in terms.values())-cov)<1e-8
    result[key]=dict(terms=terms,covariance=cov)
    print(key,result[key])
for mode in ('against','with'):
    for key,ctrl in [('raw',[]),('adjusted',BASE)]:
        d=describe(rows,'A'+mode,'B'+mode,ctrl,boot=True)
        print(mode,key,d['r'],d['ci'])
        result[mode+'_'+key]=d
write_once('components.json',result)
