"""Match rendered assignments, audit all reference predictions and verify causal prefix invariance."""
from build import ROOT, V184, build, sha, json, Q
import numpy as np
import re
NAMES=['dog','cat','cow','sheep','pig','frog']
def read(path):
    return json.loads(path.read_bytes())
def write_once(p,obj):
    if p.exists():assert read(p)==json.loads(json.dumps(obj))
    else:
        with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)
def extract():
    blocks=build()
    rt=read(ROOT/'runtime.json')
    assert sha(ROOT/'manifest.json')==rt['manifest'] and read(ROOT/'manifest.json')==blocks
    assert all(sha(ROOT.parent/p)==h for p,h in rt['scripts'].items())
    sources=[c['source'] for b in blocks for c in b['clips']]
    assert len(set(sources))==len(sources)==24
    ids=NAMES+sources
    shape=(30,2,4,2,2,2)
    h=np.empty(shape+(3,2,2048),dtype=np.int16)
    y=np.zeros(shape+(2,2))
    seen=np.zeros(shape,bool)
    loc=np.zeros(shape+(2,),int)
    audit=dict(replays=0,manifest=rt['manifest'],hashes={},other=[0,0],tie=[0,0])
    for b in blocks:
        p=ROOT/'omni'/f"{b['id']:03}.json"
        d=read(p)
        assert sha(p.with_suffix('.npz'))==d['states'] and d['manifest']==rt['manifest']
        audit['hashes'][p.name]=sha(p)
        vec=np.load(p.with_suffix('.npz'))['h']
        assert vec.dtype==np.int16 and vec.shape==(64,3,2,2048)
        old=read(V184/'omni'/f"{b['parent']:03}.json")['rows']
        for j,r,v in zip(b['rows'],d['rows'],vec,strict=True):
            a=2*b['pair']+j['target']
            name=NAMES[a]
            if b['clips']:
                clip=b['clips'][0]
                i=ids.index(clip['source'])
                assert clip['category']==name and (i-6)//4==a
            else:
                i=a
                assert 'Target animal: '+name+'\n' in j['prompt']
            assert r['audio']==125*int(i>=6) and r['query_end']==5267
            w,q,s,o,f=j['style']//4,j['q'],j['switch'],j['order'],j['flip']
            key=i,w,q,s,o,f
            assert not seen[key] and Q[q]+'\nA:' in j['prompt']
            seen[key]=True
            if q==0:
                assert all(r[k]==value for k,value in old[j['ref184']].items())
                audit['replays']+=1
            line=[l for l in j['prompt'].splitlines() if 'a baby '+name+(' is' if w else ':') in l]
            assert len(line)==1
            gold=re.findall(r'[AB]: (\w+)\.',j['prompt']).index(line[0].rstrip('.').split()[-1])
            assert gold==j['target']^s^f
            for k,head in enumerate(['fp','bf']):
                z=r[head]
                pred=r['top'][1-k]
                if pred in (32,33):assert z[pred-32]==max(z)
                audit['other'][k]+=int(pred not in (32,33))
                audit['tie'][k]+=int(z[0]==z[1])
                y[key+(k,)]=[z[gold]-z[1-gold],float(pred==32+gold)]
            loc[key]=[r['pre'],r['post']]
            h[key]=v
    assert seen.all() and np.isfinite(y).all() and audit['replays']==480
    assert (loc==loc[:,:,:,:,:,0:1]).all()
    assert (loc[...,0]==loc[:,:,0:1,...,0]).all()
    audit['query_tokens']=(loc[0,0,:,0,0,0,1]-loc[0,0,:,0,0,0,0]).tolist()
    assert np.all(loc[...,1]-loc[...,0]==np.array(audit['query_tokens'])[None,None,:,None,None,None])
    audit['option_bit_changes']=int((h[:,:,:,:,:,0]!=h[:,:,:,:,:,1]).sum())
    pre=h[:,:,:,:,:,0,:,0,:]
    audit['before_question_bit_changes']=int((pre!=pre[:,:,0:1]).sum())
    # decode the upper 16 bits of IEEE float32
    hidden=(h[:,:,:,:,:,0].astype(np.uint16).astype(np.uint32)<<16).view(np.float32).astype(float)
    assert np.isfinite(hidden).all()
    print({k:v for k,v in audit.items() if k!='hashes'})
    return ids,hidden,y,audit

if __name__=='__main__':extract()
