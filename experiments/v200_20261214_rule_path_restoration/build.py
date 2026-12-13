from pathlib import Path
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parent
V193=next(ROOT.parent.glob('v193_*'))
OLD=next(ROOT.parent.glob('v177_*'))
SEED=1951214
QUESTION='Which object do you receive for the target event in this game?'
LAYERS=(12,24,32)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as fp:
        for z in iter(lambda:fp.read(1<<20),b''):h.update(z)
    return h.hexdigest()

def save(name,obj):
    with (ROOT/name).open('x') as fp:
        json.dump(obj,fp,separators=(',',':'))
        fp.write('\n')

def build():
    p=V193/'manifest.json'
    assert sha(p)=='dd9c3fcfbdc73da75b91e321f1443cf36610cc3a3ff215172b8fc66cf3b4578d'
    blocks=[]
    seen={}
    for b in json.loads(p.read_bytes()):
        if b['cohort'] not in ('text','new'):continue
        if b['mode']=='sound':
            c=b['category']
            seen[c]=seen.get(c,0)+1
            if seen[c]!=2:continue
        rows=[]
        for j,r in enumerate(b['rows']):
            for c in r['cells']:
                if c['track']!='shared' or c['bank']!=1 or c['fmt']!=0 or c['op']!=1 or c['first']!=c['second']:continue
                assert len(r['cells'])==1 and QUESTION in r['prompt'] and r['gold']==c['gold']
                rows.append(dict(c,prompt=r['prompt'],waves=r['waves'],ref=j))
        rows.sort(key=lambda r:(r['switch'],r['trade'],r['first'],r['flip']))
        assert len(rows)==16
        for i,r in enumerate(rows):
            for n in (4,8,12):
                alt=rows[i^n]
                assert alt['gold']==r['gold']^(n!=12)
                assert alt['prompt'].split(QUESTION)[1]==r['prompt'].split(QUESTION)[1]
        blocks.append(dict(b,id=len(blocks),reference=b['id'],rows=rows))
    assert len(blocks)==24
    return blocks

if __name__=='__main__':
    data=build()
    if sys.argv[1]=='prepare':save('manifest.json',data)
    assert data==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(data),sha(ROOT/'manifest.json'))
