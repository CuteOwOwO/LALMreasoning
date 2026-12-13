"""Independent prompt decoder, old-output replication and paired readout diagnostics."""
from collections import defaultdict, Counter
from itertools import product
from math import isfinite
from build import ROOT, OLD, sha, json, re, sys, build


def decode(b,j):
    p=j['prompt']
    names={}
    for a,x,y in re.findall(r'The (\w+) is also called (\w+) and (\w+)\.',p):
        for k in (a,x,y):
            names[k]=a
    assert len(names)==6
    t=p.split('Target: ')[-1].splitlines()[0]
    if j['waves']:
        assert 'AUDIO' in t and j['waves'][0]['gain']==1
        t=next(c['category'] for c in b['clips'] if c['sha']==j['waves'][0]['sha'])
    assert names[t]==b['clips'][j['target']]['category']
    assigned={names[n]:s for n,s in re.findall('Signal assigned to (\\w+): (\\w+)',p)}
    signal=assigned[names[t]]
    if j['task']=='hint':
        assert f'The target has been assigned the {signal}.' in p
    if j['task']=='direct':
        answer=signal
    else:
        rules=re.findall('Anyone assigned the (\\w+) must enter the (\\w+) door',p)
        assert len(rules)==2 and rules[j['rev']][0]=='bell'
        answer=dict(rules)[signal]
    if j['mode']=='letter':
        opts=re.findall(r'[AB]: (\w+)\.',p)
        answer='AB'[opts.index(answer)]
    else:
        assert set(re.search(r'Reply with just (\w+) or (\w+)',p).groups())=={'blue','yellow'}
    assert answer==j['answer']
    return answer


def run(cmd):
    jobs=build()
    assert jobs==json.loads((ROOT/'manifest.json').read_bytes())
    overlap=Counter()
    cells=defaultdict(Counter)
    both=defaultdict(dict)
    runtime=json.loads((ROOT/'runtime.json').read_bytes()) if cmd!='check' else {}
    for path,hashval in runtime.get('scripts',{}).items():
        assert sha(ROOT.parent/path)==hashval
    hashes={}
    for b in jobs:
        path=ROOT/'omni'/f"{b['id']:03}.json"
        for j in b['rows']:
            decode(b,j)
        if cmd=='check' or (cmd=='partial' and not path.exists()):
            continue
        hashes[path.name]=sha(path)
        output=json.loads(path.read_bytes())
        assert output['manifest']==sha(ROOT/'manifest.json')==runtime['manifest']
        old=OLD/'omni'/path.name
        if old.exists():
            saved=json.loads(old.read_bytes())['rows']
        for j,r in zip(b['rows'],output['rows'],strict=True):
            assert bool(r['audio'])==bool(j['waves'])
            if old.exists() and j['mode']=='letter' and not j['rev'] and j['task']!='hint':
                ref=saved[j['old']]
                overlap.update(dict(n=1,top=int(ref['top']==r['decoded'][0]),scores=int(ref['logits']==r['bf'][:2])))
            for i,prec in enumerate(('bf','fp')):
                pred=r['decoded'][i]
                ok=int(pred==j['answer'])
                valid=('A','B') if j['mode']=='letter' else ('blue','yellow')
                scores=r[prec][:2] if j['mode']=='letter' else r[prec][2:]
                assert all(map(isfinite,scores))
                if pred in valid:
                    assert scores[valid.index(pred)]==max(scores)
                key='/'.join((j['task'],j['mode'],j['arm'],j['query'],prec))
                for suffix in ('', '/rev'+str(j['rev']), '/pair'+str(b['id']//4), '/block'+str(b['id'])):
                    c=cells[key+suffix]
                    c.update(dict(n=1,correct=ok,tie=int(scores[0]==scores[1]),invalid=int(pred not in valid),
                                  first=int(pred==valid[0]),changed=int(r['decoded'][0]!=pred)))
                if j['task']!='hint':
                    k=(key,b['id'],j['facts'][0],j['inv'],j['rev'],j['flip'])
                    assert j['target'] not in both[k]
                    both[k][j['target']]=ok
    for (key,*_),v in both.items():
        assert len(v)==2
        cells[key].update(dict(pairs=1,both=int(all(v.values()))))
    print('validated',sum(len(b['rows']) for b in jobs),'rows, results',len(hashes),'overlap',dict(overlap))
    if cmd=='check' or not cells:
        return
    def acc(key,prec='bf'):
        c=cells[key+'/'+prec]
        return c['correct']/c['n']
    checks={arm+'_direct':acc('direct/letter/'+arm+'/sound')>=.8 for arm in ['name','novel']}
    diagnostics={}
    for mode in ('letter','word'):
        checks[mode+'_hint']=acc('hint/'+mode+'/name/name')>=.95
        checks[mode+'_text']=acc('gate/'+mode+'/name/name')>=.8
        for prec in ('bf','fp'):
            effect=sum((1 if a==q else -1)*acc(f'gate/{mode}/{a}/{q}',prec)
                       for a,q in product(('name','novel'),repeat=2))/2
            diagnostics[mode+'/'+prec]=effect
    for key in sorted(cells.copy()):
        if key.endswith('/bf'):
            c=cells[key]
            fp=cells[key[:-2]+'fp']
            print(key,c['correct'],c['n'],'fp',fp['correct'],'ties',c['tie'],'invalid',c['invalid'],'both',c.get('both'))
    print(checks,diagnostics)
    if cmd=='full':
        assert len(hashes)==12 and overlap['n']==432
        report=dict(outputs=hashes,overlap=overlap,checks=checks,matched_minus_crossed=diagnostics,cells=cells)
        path=ROOT/'report.json'
        raw=json.dumps(report,indent=2,sort_keys=True)+'\n'
        if path.exists():
            assert path.read_text()==raw
        else:
            with path.open('x') as f:
                f.write(raw)


if __name__=='__main__':
    assert sys.argv[1] in ('check','partial','full')
    run(sys.argv[1])
