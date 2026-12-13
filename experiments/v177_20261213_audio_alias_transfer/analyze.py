"""Score fixed outputs. Self-test runs with in-memory predictions only."""
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
import sys
import numpy as np
from pilot import HERE, ARMS, QUERIES, BITS, SEED, REV, sha, audit

MANIFEST = HERE/'manifest.json'
EXPECTED = json.loads((HERE/'design.json').read_text())['manifest']
SMOKE = (12,0,5,10)


def load(blocks):
    for b in blocks:
        path=HERE/'omni'/f"{b['id']:03}.json"
        data=json.loads(path.read_bytes())
        assert data['manifest']==EXPECTED
        assert len(data['rows'])==len(b['jobs'])
        for job,row in zip(b['jobs'],data['rows'],strict=True):
            assert (row['audio_tokens']>0)==bool(job['waves'])
            assert len(row['logits'])==2 and all(map(math.isfinite,row['logits']))
        yield b, data['rows']


def summarize(b,rows):
    groups=defaultdict(dict)
    for j,r in zip(b['jobs'],rows,strict=True):
        key=(j['target'],*j['facts'],j['inv'],j['flip'])
        a=groups[j['arm'],j['query'],j['task']]
        assert key not in a
        top=r['top'].strip()
        ok=None if j['gold'] is None else int(top==j['labels'][j['gold']])
        L=(r['logits'][0]-r['logits'][1])*(-1)**(j['flip']^j['inv'])
        a[key]=(ok,L,top)
    out={}
    for (arm,q,task),a in groups.items():
        diff={k:v[0] for k,v in a.items() if k[1]!=k[2]}
        both=[v*diff[(1,*k[1:])] for k,v in diff.items() if k[0]==0]
        current=[v for k,v in a.items() if k[1]>=0]
        base=[v for k,v in a.items() if k[1]<0]
        d=dict(diff=mean(diff.values()),both=mean(both),all=mean(v[0] for v in current),
               top_A=mean(int(v[2]=='A') for v in current),
               invalid=mean(int(v[2] not in ('A','B')) for v in current),
               n_diff=len(diff),n_all=len(current))
        if task in ('direct','gate'):
            direct,irrelevant=[],[]
            for (t,s0,s1,inv,flip),(_,l,_) in a.items():
                if s0<0:
                    continue
                direct.append(l*(-1)**((s0,s1)[t]))
                irrelevant.append(l*(-1)**((s0,s1)[1-t]))
            baseline=mean(v[1] for v in base)
            d.update(alpha=mean(direct),beta=mean(irrelevant),b=baseline,
                     kappa=mean(v[1] for v in current)-baseline)
        else:
            d.update(before=mean(v[0] for v in base))
        out[arm+'/'+q+'/'+task]=d
    for task in ('direct','gate','keep','recognize'):
        a=groups['name','sound',task]
        n=groups['novel','sound',task]
        pairs=[(a[k][0],n[k][0]) for k in a if k[1]!=k[2]]
        out['moves/'+task]=dict(gain=pairs.count((0,1)),loss=pairs.count((1,0)))
    assert len(out)==len(ARMS)*len(QUERIES)*4+4
    return out


def aggregate(results):
    return {key:{metric:mean(row[key][metric] for row in results)
                 for metric in val} for key,val in results[0].items() if not key.startswith('moves/')}


def contrasts(table):
    delta={task:table['novel/sound/'+task]['diff']-table['name/sound/'+task]['diff']
           for task in ('direct','gate','keep','recognize')}
    delta['interaction']=delta['gate']-delta['direct']
    return delta


def report(data,small):
    scores={}
    for b,rows in data:
        if b['id']==12:
            oracle=mean(int(r['top'].strip()==j['labels'][j['gold']]) for j,r in zip(b['jobs'],rows,strict=True))
        else:
            scores[b['id']]=summarize(b,rows)
    assert set(scores)==(set(SMOKE[1:]) if small else set(range(12)))
    all_scores=list(scores.values())
    table=aggregate(all_scores)
    delta=contrasts(table)
    checks={'oracle':oracle>=.95,'text_gate':table['name/name/gate']['diff']>=.8,
            'silence':all(v['both']==0 for k,v in table.items() if '/silence/' in k)}
    for arm in ('name','novel'):
        for task in ('recognize','keep','direct'):
            value=table[arm+'/sound/'+task]
            checks[arm+'_'+task]=value['diff' if task=='direct' else 'before']>=.8
    result=dict(manifest=EXPECTED,smoke=small,oracle=oracle,checks=checks,
                table=table,novel_minus_name=delta,
                moves={k:{metric:sum(row[k][metric] for row in all_scores) for metric in val}
                       for k,val in all_scores[0].items() if k.startswith('moves/')},
                per_pair={str(i):contrasts(aggregate([v for k,v in scores.items() if k//4==i]))
                          for i in range(3)},blocks=scores)
    if not small:
        indices=np.random.default_rng(SEED).integers(0,12,(10000,12))
        result['ci95']={}
        for metric in delta:
            values=np.array([contrasts(s)[metric] for s in all_scores])
            result['ci95'][metric]=np.quantile(values[indices].mean(1),[.025,.975]).tolist()
        result['candidate_reversal']=bool(all(checks.values()) and delta['direct']>=.05 and delta['gate']<=-.05)
        result['candidate_separation']=bool(all(checks.values()) and abs(delta['gate'])>=.1 and
                                            max(abs(delta[k]) for k in ('direct','keep','recognize'))<=.05)
    return result


def synthetic(blocks,strategy):
    for b in blocks:
        rows=[]
        for j in b['jobs']:
            g=j['gold']
            if strategy=='A' or j.get('query')=='silence' or g is None:
                g=0
            elif strategy=='distractor' and j['task'] in ('direct','gate'):
                g=j['facts'][1-j['target']]^j['flip']^j['inv']
            elif strategy=='misroute' and j['task']=='gate' and j['arm']=='novel':
                g=1-g
            rows.append(dict(top='AB'[g],logits=[1-g,g]))
        yield b,rows


def main(cmd):
    assert sha(MANIFEST)==EXPECTED
    data=json.loads(MANIFEST.read_bytes())
    audit(data)
    blocks=data['blocks']
    if cmd=='test':
        for strategy in ('oracle','A','distractor','misroute'):
            r=report(synthetic(blocks,strategy),False)
            gate=r['table']['name/sound/gate']
            if strategy=='oracle':
                assert all(r['checks'].values()) and gate['alpha']==gate['both']==1 and gate['beta']==0
            if strategy=='A':
                assert not all(r['checks'].values()) and gate['alpha']==gate['both']==0 and gate['diff']==.5
            if strategy=='distractor':
                assert gate['alpha']==gate['diff']==0 and gate['beta']==1
            if strategy=='misroute':
                assert r['candidate_separation'] and r['novel_minus_name']['interaction']==-1
            print(strategy,'OK')
        return
    assert cmd in ('smoke','full')
    small=cmd=='smoke'
    if small:
        blocks=[b for b in blocks if b['id'] in SMOKE]
    reference=json.loads(next(HERE.parent.glob('v176_*/runtime_omni.json')).read_bytes())
    for stage in (['smoke'] if small else ['smoke','rest']):
        runtime=json.loads((HERE/f'runtime_{stage}.json').read_bytes())
        assert runtime['manifest']==EXPECTED and runtime['revision']==REV and runtime['seed']==SEED
        assert runtime['weights']==reference['weights']
        assert runtime['scripts'][str(HERE.name+'/score.py')]==sha(HERE/'score.py')
    result=report(load(blocks),small)
    result['outputs']={str(b['id']):sha(HERE/'omni'/f"{b['id']:03}.json") for b in blocks}
    print(result['checks'],result['novel_minus_name'],result['moves'])
    out=HERE/f'{cmd}.json'
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if out.exists():
        assert out.read_text()==raw
    else:
        with out.open('x') as h:
            h.write(raw)


if __name__=='__main__':
    main(sys.argv[1])
