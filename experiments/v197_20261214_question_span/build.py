import importlib.util
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
V195=next(ROOT.parent.glob('v195_*'))
spec=importlib.util.spec_from_file_location('parent195',V195/'build.py')
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
OLD=parent.OLD
sha=parent.sha
SEED=1971214
QUESTION=parent.QUESTION
LAYERS=(24,32,36)

def save(name,obj):
    with (ROOT/name).open('x') as fp:
        json.dump(obj,fp,separators=(',',':'))
        fp.write('\n')

def build():
    p=V195/'manifest.json'
    assert sha(p)=='2910af18ae5d0d90cd57ab051901966dcb54c574dec98c0838dc574602136e00'
    used=set()
    rows=[]
    for b in json.loads(p.read_bytes()):
        if b['mode']=='sound':
            if b['category'] in used: continue
            used.add(b['category'])
        rows.append(dict(b,id=len(rows),ref195=b['id']))
    assert len(rows)==24 and len(used)==12
    return rows

if __name__=='__main__':
    data=build()
    if sys.argv[1]=='prepare':save('manifest.json',data)
    assert data==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(data),sha(ROOT/'manifest.json'))
