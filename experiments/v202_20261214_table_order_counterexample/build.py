from pathlib import Path
import importlib.util
import json
import sys
ROOT=Path(__file__).resolve().parent
V193=next(ROOT.parent.glob('v193_*'))
OLD=next(ROOT.parent.glob('v177_*'))
SEED=2011214
spec=importlib.util.spec_from_file_location('parent193',V193/'build.py')
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
sha=parent.sha
def save(name,obj):
    with (ROOT/name).open('x') as fp:
        json.dump(obj,fp,separators=(',',':'))
        fp.write('\n')
def reorder(p):
    lines=p.splitlines()
    begin=next(i for i,line in enumerate(lines) if line.startswith('You are playing a trading game.'))+1
    assert lines[begin+4].startswith('Target event: ')
    return '\n'.join(lines[:begin]+lines[begin+2:begin+4]+lines[begin:begin+2]+lines[begin+4:])+'\n'
def build():
    path=V193/'manifest.json'
    assert sha(path)=='dd9c3fcfbdc73da75b91e321f1443cf36610cc3a3ff215172b8fc66cf3b4578d'
    out=[]
    for block in json.loads(path.read_bytes()):
        selected=[]
        for j,r in enumerate(block['rows']):
            if r['cells'][0]['track']!='shared':continue
            selected.append(dict(r,ref=j,reversed=0))
            if r['cells'][0]['op']:
                prompt=reorder(r['prompt'])
                assert prompt!=r['prompt'] and reorder(prompt)==r['prompt']
                selected.append(dict(r,ref=j,reversed=1,prompt=prompt))
        assert len(selected)==288
        assert len({r['prompt'] for r in selected})==len(selected)
        out.append(dict(block,rows=selected))
    assert len(out)==60
    return out
if __name__=='__main__':
    x=build()
    if sys.argv[1]=='prepare':save('manifest.json',x)
    assert x==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(x),sha(ROOT/'manifest.json'))
