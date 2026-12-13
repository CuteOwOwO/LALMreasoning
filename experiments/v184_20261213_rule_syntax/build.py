from pathlib import Path
from itertools import groupby
import hashlib,json,sys,random,re
ROOT=Path(__file__).resolve().parent
OLD=next(ROOT.parent.glob('v177_*'))
V180=next(ROOT.parent.glob('v180_*'))
V183=next(ROOT.parent.glob('v183_*'))
SEED=1841213

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()

def save(name,obj):
    with (ROOT/name).open('x') as f:
        f.write(json.dumps(obj,separators=(',',':'))+'\n')

def convert(p,k):
    def sub(m):
        n,w=m.groups()
        return [m[0],f'The game word for a baby {n}: {w}.',f'Game word for a baby {n} is {w}.',
                f'The game word for a baby {n} is {w}.',f'In this game, a baby {n} is called {w}.',
                f'In this game, {w} is the word for a baby {n}.'][k]
    prompt,count=re.subn(r'Game word for a baby (\w+): (\w+)\.',sub,p)
    assert count==2
    return prompt

def build():
    assert sha(V180/'manifest.json')=='9d5b34f090710f24ec01c9e8f3c22282decbc040e750cb769db9ba84bf22d282'
    assert sha(V183/'manifest.json')=='2c10aed4b13645e03a8ddc2f52b3e8721a9edc520f1ad28a216a650bf143a60d'
    blocks=[]
    for b in json.loads((V183/'manifest.json').read_bytes()):
        if b['style']!='000' or b['kind']!='A': continue
        for k in range(6):
            rows=[dict(j,prompt=convert(j['prompt'],k),ref=i) for i,j in enumerate(b['rows'])]
            blocks.append(dict(id=len(blocks),mode='text',pair=b['pair'],parent=b['id'],clips=[],style=k,rows=rows))
    sounds=[b for b in json.loads((V180/'manifest.json').read_bytes()) if b['mode']=='sound']
    rng=random.Random(SEED)
    for animal,group in groupby(sounds,key=lambda b:b['clips'][0]['category']):
        for b in rng.sample(sorted(group,key=lambda b:b['clips'][0]['id']),8):
            rows=[dict(j,prompt=convert(j['prompt'],k),ref=i,target=b['target'],style=k) for k in (0,3,4)
                  for i,j in enumerate(b['rows']) if j['kind']=='A' and j['switch'] is not None]
            blocks.append(dict(id=len(blocks),mode='sound',pair=b['pair'],parent=b['id'],clips=b['clips'],rows=rows))
    assert len(blocks)==84 and sum(len(b['rows']) for b in blocks)==1728
    assert len({c['source'] for b in blocks for c in b['clips']})==48
    return blocks

if __name__=='__main__':
    data=build()
    if sys.argv[1]=='prepare':save('manifest.json',data)
    assert data==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(data),sha(ROOT/'manifest.json'))
