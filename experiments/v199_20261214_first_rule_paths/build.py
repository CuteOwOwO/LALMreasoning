import json
from pathlib import Path
import importlib.util
import sys
ROOT=Path(__file__).resolve().parent
V197=next(ROOT.parent.glob('v197_*'))
spec=importlib.util.spec_from_file_location('parent197',V197/'build.py')
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
sha=parent.sha
OLD=parent.OLD
QUESTION=parent.QUESTION
LAYERS=parent.LAYERS
SEED=1981214
def build():
    assert sha(V197/'manifest.json')=='50d375b0a0bfc5aba815eec68bcd95acdb7c30b6fd4814e0d50032497b7aa80d'
    return parent.build()
def save(name,value):
    import json
    with (ROOT/name).open('x') as f:
        json.dump(value,f,separators=(',',':'))
        f.write('\n')
if __name__=='__main__':
    import json
    rows=build()
    if sys.argv[1]=='prepare':save('manifest.json',rows)
    assert rows==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(rows),sha(ROOT/'manifest.json'))
