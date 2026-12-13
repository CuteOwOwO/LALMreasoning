from pathlib import Path
from itertools import product
import importlib.util
import json
import sys
ROOT=Path(__file__).resolve().parent
V191=next(ROOT.parent.glob('v191_*'))
V190=next(ROOT.parent.glob('v190_*'))
OLD=next(ROOT.parent.glob('v177_*'))
SEED=1931214
spec=importlib.util.spec_from_file_location('parent191',V191/'build.py')
root_parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(root_parent)
parent=root_parent.parent
sha=parent.sha

def save(name,obj):
    with (ROOT/name).open('x') as f:
        json.dump(obj,f,separators=(',',':'))
        f.write('\n')

def build():
    old=json.loads((V191/'manifest.json').read_bytes())
    assert sha(V191/'manifest.json')=='f5e6f33f1b6ad4104367a9429880f8c4dc1c1c2f4753a3e2d0bd7d452b5c018c'
    target_blocks=[('text',r) for r in old if r['mode']=='text']
    target_blocks += [('bridge',r) for r in json.loads((V190/'manifest.json').read_bytes()) if r['mode']=='sound']
    count={}
    for r in old:
        if r['cohort']!='new':continue
        cat=r['category']
        count[cat]=count.get(cat,0)+1
        if count[cat]<=2:target_blocks.append(('new',r))
    blocks=[]
    for cohort,b in target_blocks:
        target=b['target']
        labels=[x[1] for x in parent.EVENTS[b['pair']]]
        clips=b['clips']
        mode=b['mode']
        display=labels[target] if mode=='text' else parent.AUDIO
        waves=[] if mode=='text' else [dict(path=clips[0]['path'],sha=clips[0]['sha'],mute=False)]
        records={}
        def add(prompt,meta):
            if prompt in records:
                assert records[prompt]['gold']==meta['gold']
            else:
                records[prompt]=dict(prompt=prompt,waves=waves,gold=meta['gold'],cells=[])
            records[prompt]['cells'].append(meta)
        if mode=='text':
            for j in b['rows']:
                if j['op']!=1:continue
                p=j['prompt']
                for q,ask in enumerate([*parent.QUESTIONS[2],
                    'First identify the color tag for the target event. Next find the object listed for that color tag. Which object is it?']):
                    new=p.replace(parent.QUESTIONS[2][j['bank']],ask)
                    assert ask in new
                    add(new,dict(track='cross',q=q,**{k:j[k] for k in ('bank','switch','trade','first','second','flip','gold')}))
        for bank,fmt,op,switch,trade,first,second,flip in product(range(2),repeat=8):
            tags,objects=root_parent.BANKS[bank]
            if op:
                lines=['You are playing a trading game. The target event gives you a tag. The tag trades for one object.']
                for i in [first,1-first]:
                    lines.append(f'If the event is {labels[i]}, you receive the {tags[i^switch]} tag.' if fmt==0 else
                                 f'The {tags[i^switch]} tag goes with {labels[i]}.')
                for i in [second,1-second]:
                    lines.append(f'If you trade the {tags[i]} tag, you receive the {objects[i^trade]}.' if fmt==0 else
                                 f'The {tags[i]} tag can be exchanged for the {objects[i^trade]}.')
            else:
                lines=['You are playing a trading game. The target event gives you one object.']
                for i in [first,1-first]:
                    lines.append(f'If the event is {labels[i]}, you receive the {objects[i^switch^trade]}.' if fmt==0 else
                                 f'The {objects[i^switch^trade]} goes with {labels[i]}.')
            choices=objects[::1-2*flip]
            lines.extend([f'Target event: {display}', 'Which object do you receive for the target event in this game?',
                          f'A: {choices[0]}. B: {choices[1]}. Reply with just A or B.'])
            p=parent.START+'\n'.join(lines)+'\n'
            add(p,dict(track='shared',fmt=fmt,op=op,bank=bank,switch=switch,trade=trade,first=first,second=second,flip=flip,
                       gold=target^switch^trade^flip))
        rows=list(records.values())
        assert len(rows)==(352 if mode=='text' else 160),len(rows)
        blocks.append(dict(id=len(blocks),pair=b['pair'],target=target,category=b['category'],cohort=cohort,mode=mode,clips=clips,rows=rows))
    assert len(blocks)==60
    assert len({b['clips'][0]['source'] for b in blocks if b['clips']})==48
    return blocks

if __name__=='__main__':
    blocks=build()
    if sys.argv[1]=='prepare':save('manifest.json',blocks)
    assert blocks==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(blocks),sum(len(b['rows']) for b in blocks),sha(ROOT/'manifest.json'))
