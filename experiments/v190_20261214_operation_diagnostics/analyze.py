from build import ROOT, PARENT, parent, build, sha, json, save, SEED
import numpy as np
import re
import sys
from collections import defaultdict

def read(p): return json.loads(p.read_bytes())

def render_check(block,row):
    events=[label for _,label in parent.EVENTS[block['pair']]]
    i=block['target']
    arm=row['arm']
    prompt=row['prompt']
    opts=re.findall(r'[AB]: ([^\.]+)\.',prompt)
    tags=dict(re.findall(r'If the event is (.*?), you receive the (\w+) tag\.',prompt))
    trades=dict(re.findall(r'If you trade the (\w+) tag, you receive the (\w+)\.',prompt))
    if arm in ('a','d'):
        answer=tags[events[i^1]]
    elif arm=='b':
        answer=events[i^1]
    elif arm=='c':
        answer=dict(re.findall(r'If the target is (.*?), use the other event and receive the (\w+) tag\.',prompt))[events[i]]
    elif arm in ('e','f','g'):
        answer=trades[tags[events[i]]]
    else:
        answer=dict(re.findall(r'If the event is (.*?), you receive the (\w+)\.',prompt))[events[i]]
    assert opts[row['gold']]==answer
    if arm=='d':assert f'other event is {events[i^1]}.' in prompt
    if arm=='f':assert f'The target event is {events[i]}.' in prompt
    if arm=='g':assert f'The target event gives the {tags[events[i]]} tag.' in prompt

def summarize(data):
    result={}
    for mode in ['text','sound']:
        x=[r for r in data if r['mode']==mode]
        a=np.array([r['p'] for r in x])
        result[mode]=dict(n=len(x),rate=a.mean(0).tolist(),by_category={})
        cats=np.array([r['category'] for r in x])
        for c in np.unique(cats):
            result[mode]['by_category'][str(c)]=a[cats==c].mean(0).tolist()
        if mode=='sound':
            rng=np.random.default_rng(SEED)
            ix=np.concatenate([rng.choice(np.flatnonzero(cats==c),size=(5000,int((cats==c).sum()))) for c in np.unique(cats)],axis=1)
            deltas=a-a[:,[0,0,0,0,4,4,4,4]]
            result[mode]['delta']=deltas.mean(0).tolist()
            result[mode]['delta_ci']=np.quantile(deltas[ix].mean(1),[.025,.975],axis=0).T.tolist()
    return result

def full():
    rt=read(ROOT/'runtime0.json')
    assert rt['manifest']==sha(ROOT/'manifest.json')
    assert all(sha(ROOT.parent/k)==v for k,v in rt['scripts'].items())
    result=[]
    audit=[]
    for b in build():
        p=ROOT/'omni0'/f"{b['id']:03}.json"
        d=read(p)
        assert d['id']==b['id'] and d['manifest']==rt['manifest']
        try: old=read(PARENT/f"omni{b['reference']%2}"/f"{b['reference']:03}.json")['rows']
        except FileNotFoundError:old=None
        rows={a:[] for a in 'abcdefgh'}
        for r,s in zip(b['rows'],d['rows'],strict=True):
            arm,gold=r['arm'],r['gold']
            if old and arm in 'ae':
                ref=old[r['ref']]
                audit.append(dict(mode=b['mode'],arm=arm,top=ref['top'][1]==s['top'][1],err=max(abs(a-b) for a,b in zip(ref['fp'],s['fp']))))
            p=s['top'][1]
            g=(p==32+gold)
            wrong=(p==33-gold)
            assert not g or not wrong
            margin=s['fp'][gold]-s['fp'][1-gold]
            rows[arm].append((g,wrong,margin,s['top'][0]==32+gold))
        assert all(len(rs)==8 for rs in rows.values())
        values=np.array(list(rows.values())).mean(1)
        result.append(dict(mode=b['mode'],category=b['category'],pair=b['pair'],source=b['clips'][0]['source'] if b['clips'] else b['category'],
                           hash=sha(ROOT/'omni0'/f"{b['id']:03}.json"),p=values[:,0].tolist(),wrong=values[:,1].tolist(),
                           margin=values[:,2].tolist(),bf=values[:,3].tolist()))
    s=summarize(result)
    for mode in ['text','sound']:
        matching=[d for d in audit if d['mode']==mode]
        wrong=float(np.mean([x['wrong'][0] for x in result if x['mode']==mode]))
        s[mode]['a_direct']=wrong
        s[mode]['repeat']=dict(n=len(matching),same=sum(d['top'] for d in matching),
                                max_error=max((d['err'] for d in matching),default=None))
        print(mode,s[mode]['rate'],wrong,s[mode]['repeat'])
    save('summary.json',s)
    save('recordings.json',result)

if __name__=='__main__':
    blocks=build()
    assert blocks==read(ROOT/'manifest.json')
    for b in blocks:
        for r in b['rows']: render_check(b,r)
    print('verified',64*len(blocks),'questions')
    if sys.argv[1]=='full':full()
