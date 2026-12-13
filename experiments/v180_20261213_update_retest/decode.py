"""Check gold labels from the displayed English prompts, independently of the scoring keys."""
from build import ROOT,V81,sha,build,json,sys
from audit81 import write_once
from statistics import mean
import re
from math import isfinite

BABY=dict(dog='puppy',cat='kitten',cow='calf',sheep='lamb',pig='piglet',frog='tadpole')
CALL=dict(dog='bark',cat='meow',cow='moo',sheep='bleat',pig='oink',frog='croak')
NAMES=[['dog','cat'],['cow','sheep'],['pig','frog']]


def verify(b,j):
    p=j['prompt']
    names=NAMES[b['pair']]
    name=names[b['target']]
    assert j['flip'] in (0,1)
    opts=re.findall(r'[AB]: (\w+)\.',p)
    kind=j['kind']
    t=p.split('Target animal: ')[1].splitlines()[0]
    if b['mode']=='text':
        assert t==name and not j['waves']
    else:
        wave=j['waves'][0]
        clip=b['clips'][0]
        assert name==clip['category'] and 'AUDIO' in t
        assert wave['sha']==clip['sha'] and wave['path']==clip['path']
        assert wave['mute']==(b['mode']=='mute')
    baseline=dict(A=BABY[name],B=CALL[name],C=['bell','flute'][names.index(name)],R=name)[kind]
    assert opts.index(baseline)==b['target']^j['flip']
    if j['switch'] is None:
        assert kind=='R' or p.count('unspecified')==2
        return
    found=dict(A=r'Game word for a baby (\w+): (\w+)',B=r'The call of the (\w+) has the game name (\w+)',C=r'Signal assigned to (\w+): (\w+)')
    matches=re.findall(found[kind],p)
    assert [k for k,_ in matches]==names[::1-2*j['order']]
    assert set(opts)=={v for k,v in matches}
    assert opts.index(dict(matches)[name])==j['switch']^b['target']^j['flip']


def extract(b,rows,t,prec):
    values={}
    for j,r in zip(b['rows'],rows,strict=True):
        key=(j['kind'],j['switch'],j['order'],j['flip'])
        assert key not in values
        idx=t^j['flip']
        y=idx^(j['switch'] or 0)
        z=r[prec]
        pred=r['decoded'][int(prec=='fp')]
        assert bool(r['audio'])==bool(j['waves'])
        assert all(map(isfinite,z))
        if pred in ('A','B'):
            assert z['AB'.index(pred)]==max(z)
        values[key]=(z[idx]-z[1-idx],int(pred=='AB'[y]),int(pred not in ('A','B')),int(z[0]==z[1]))
    result=dict(animal=NAMES[b['pair']][t],mode=b['mode'],block=b['id'])
    result.update(invalid=sum(v[2] for v in values.values()),ties=sum(v[3] for v in values.values()))
    bits=range(2)
    for kind in 'RAB':
        pairs=[values[kind,None,None,f] for f in bits]
        result[kind+'0']=mean(v[0] for v in pairs)
        result[kind+'base']=mean(v[1] for v in pairs)
    for k in 'ABC':
        for order in bits:
            result[k+str(order)+'S']=mean((values[k,0,order,f][0]-values[k,1,order,f][0])/2 for f in bits)
        result[k+'S']=mean(result[k+str(o)+'S'] for o in bits)
        result[k+'both']=mean(values[k,0,o,f][1]*values[k,1,o,f][1] for f in bits for o in bits)
        for i,s in enumerate(('agree','conflict')):
            rows0=[values[k,i,o,f] for f in bits for o in bits]
            result[k+s]=mean(v[1] for v in rows0)
            result[k+s+'margin']=mean(v[0]*(-1)**i for v in rows0)
        assert abs(2*result[k+'S']-result[k+'agreemargin']-result[k+'conflictmargin'])<1e-6
    return result


def main(cmd):
    assert cmd in ('check','full')
    data=build()
    assert data==json.loads((ROOT/'manifest.json').read_bytes())
    for b in data:
        for j in b['rows']:
            verify(b,j)
    print('verified',sum(len(b['rows']) for b in data),'questions')
    if cmd=='check':
        return
    runtime=json.loads((ROOT/'runtime.json').read_bytes())
    for p,h in runtime['scripts'].items():
        assert sha(ROOT.parent/p)==h
    assert sha(ROOT/'manifest.json')==runtime['manifest']
    features=json.loads((ROOT/'features.json').read_bytes())['features']
    out=dict(fp=[],bf=[],hashes={})
    for b in data:
        p=ROOT/'omni'/f"{b['id']:03}.json"
        d=json.loads(p.read_bytes())
        assert d['manifest']==runtime['manifest']
        out['hashes'][p.name]=sha(p)
        for prec in ('fp','bf'):
            for t in (range(2) if b['mode']=='mute' else [b['target']]):
                r=extract(b,d['rows'],t,prec)
                if b['mode']=='sound':
                    c=b['clips'][0]
                    r.update(id=c['id'],source=c['source'],**features[c['id']])
                out[prec].append(r)
    write_once('recordings.json',out)

if __name__=='__main__':
    main(sys.argv[1])
