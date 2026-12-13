from pathlib import Path
from collections import Counter
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent
OLD=next(ROOT.parent.glob('v177_*'))
V184=next(ROOT.parent.glob('v184_*'))
SEED=1851213
Q=['In this game, what is the word for a baby of the target animal?',
   'What is a baby of the target animal called in this game?',
   'Which word does the game assign to a baby of the target animal?',
   'According to the two rules above, what do we call a baby of the target animal?']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def save(name,obj):
    with (ROOT/name).open('x') as f:
        f.write(json.dumps(obj,separators=(',',':'))+'\n')
def build():
    assert sha(V184/'manifest.json')=='9249a25b16e56b209246fa229d79339fc1f56cc9b2ef6364379f90f273d03ed8'
    blocks=[]
    count=Counter()
    for b in json.loads((V184/'manifest.json').read_bytes()):
        if b['mode']=='text':
            if b['pair']>=3 or b['style'] not in (0,4):continue
        else:
            animal=b['clips'][0]['category']
            count[animal]+=1
            if count[animal]>4:continue
        rows=[]
        for i,j in enumerate(b['rows']):
            w=j.get('style',b.get('style'))
            if w not in (0,4):continue
            assert j['prompt'].count(Q[0])==1
            for q,ask in enumerate(Q):
                rows.append(dict(j,style=w,q=q,ref184=i,prompt=j['prompt'].replace(Q[0],ask)))
        assert len(rows)==64
        blocks.append(dict(id=len(blocks),mode=b['mode'],pair=b['pair'],parent=b['id'],clips=b['clips'],rows=rows))
    assert len(blocks)==30
    return blocks
if __name__=='__main__':
    data=build()
    if sys.argv[1]=='prepare':save('manifest.json',data)
    assert data==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(data),sha(ROOT/'manifest.json'))
