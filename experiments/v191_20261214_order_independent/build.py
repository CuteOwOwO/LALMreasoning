from pathlib import Path
from itertools import product
from collections import defaultdict
import importlib.util
import json
import random
import sys
ROOT=Path(__file__).resolve().parent
PARENT=next(ROOT.parent.glob('v189_*'))
OLD=next(ROOT.parent.glob('v177_*'))
SEED=1911214
spec=importlib.util.spec_from_file_location('parent189',PARENT/'build.py')
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
sha=parent.sha
BANKS=[(('pink','black'),('bell','ring')), (('white','orange'),('pen','hat'))]

def save(name,obj):
    with (ROOT/name).open('x') as f:
        json.dump(obj,f,separators=(',',':'))
        f.write('\n')

def build():
    d=parent.build()
    prior=[b for b in d if b['mode']=='sound']
    source={b['clips'][0]['source'] for b in prior}
    manifest=parent.V81/'manifest.json'
    full=json.loads(manifest.read_bytes())
    unique={}
    for row in sorted(full,key=lambda r:r['id']):
        unique.setdefault(row['source'],row)
    by=defaultdict(list)
    for row in unique.values():
        if row['source'] not in source:by[row['category']].append(row)
    rng=random.Random(SEED)
    blocks=[]
    for pair,events in enumerate(parent.EVENTS):
        labels=[name for _,name in events]
        for target,(name,_) in enumerate(events):
            ref=[b['clips'][0] for b in prior if b['category']==name and b['clips'][0]['fold']==5][:4]
            new=[dict(id=r['id'],source=r['source'],category=name,fold=r['fold'],path=r['paths']['sound'],sha=r['sha']['sound'])
                 for r in rng.sample(by[name],min(4,len(by[name])))]
            for cohort, clip in [('text',None)]+[('bridge',r) for r in ref]+[('new',r) for r in new]:
                mode='text' if clip is None else 'sound'
                rows=parent.make_rows(pair,target,mode,clip)[:2]
                shown=labels[target] if clip is None else parent.AUDIO
                waves=[] if clip is None else [dict(path=clip['path'],sha=clip['sha'],mute=False)]
                for bank,op,switch,trade,first,second,flip in product(range(2),repeat=7):
                    tags,objects=BANKS[bank]
                    lines=['Use the game assignments below.']
                    for i in [first,1-first]:
                        lines.append(f'If the event is {labels[i]}, you receive the {tags[i^switch]} tag.')
                    for i in [second,1-second]:
                        lines.append(f'If you trade the {tags[i]} tag, you receive the {objects[i^trade]}.')
                    question=parent.QUESTIONS[2*op][bank]
                    opts=(objects if op else tags)[::1-2*flip]
                    lines.extend([f'Target event: {shown}',question,f'A: {opts[0]}. B: {opts[1]}. Reply with just A or B.'])
                    g=target^switch^flip^(trade if op else 0)
                    rows.append(dict(bank=bank,op=op,switch=switch,trade=trade,first=first,second=second,flip=flip,gold=g,
                                     prompt=parent.START+'\n'.join(lines)+'\n',waves=waves))
                blocks.append(dict(id=len(blocks),mode=mode,cohort=cohort,pair=pair,target=target,category=name,
                                   clips=[] if clip is None else [clip],rows=rows))
    assert len({b['clips'][0]['source'] for b in blocks if b['clips']})==len(blocks)-12
    return blocks

if __name__=='__main__':
    blocks=build()
    if sys.argv[1]=='prepare':save('manifest.json',blocks)
    assert blocks==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(blocks),sha(ROOT/'manifest.json'))
