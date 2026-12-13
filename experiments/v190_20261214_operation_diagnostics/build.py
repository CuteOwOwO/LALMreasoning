from pathlib import Path
import importlib.util
import json
import re
import sys
ROOT=Path(__file__).resolve().parent
PARENT=next(ROOT.parent.glob('v189_*'))
OLD=next(ROOT.parent.glob('v177_*'))
SEED=1901214
spec=importlib.util.spec_from_file_location('parent189',PARENT/'build.py')
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
sha=parent.sha

def save(name,obj):
    with (ROOT/name).open('x') as f:
        json.dump(obj,f,separators=(',',':'))
        f.write('\n')

def build():
    source=PARENT/'manifest.json'
    assert sha(source)=='9600228816c4d733b83e365c652cb623716236ef07b3a09e81e2138d257d0490'
    counts={}
    blocks=[]
    for b in json.loads(source.read_bytes()):
        labels=[name for _,name in parent.EVENTS[b['pair']]]
        target=b['target']
        mode=b['mode']
        if mode=='mute':continue
        if mode=='sound':
            if b['clips'][0]['fold']!=5:continue
            i=counts.get(b['category'],0)
            counts[b['category']]=i+1
            if i>=2:continue
        rows=[]
        for index,j in enumerate(b['rows']):
            if j.get('bank')!=1 or j.get('wording')!=0 or j['op'] not in [1,2]:continue
            p=j['prompt']
            rule='Which' if j['op']==2 else 'There'
            head,ask=p.split('\n'+('Use the target event to get' if rule=='Which' else 'There are exactly two events.'),1)
            ending=p[p.index('\nA: '):]
            other=labels[target^1]
            colors,objects=parent.BANKS[1]
            sw,trade,flip=[j[k] for k in ['switch','trade','flip']]
            gold=j['gold']
            tag=colors[target^sw]
            key=j['op']
            if key==1:
                opt=labels[::1-2*flip]
                query='\nThere are exactly two events in the rules. Which event is the other event, the one that is different from the target event?'
                first_lines=re.findall(r'If the event is .*?\n',head)
                assert len(first_lines)==2
                a,bb=re.findall(r'If the event is (.*?), you receive the (\w+) tag\.',head)[0]
                replaced={}
                for k,l in enumerate(labels):
                    replaced[l]=f'If the target is {l}, use the other event and receive the {colors[k^1^sw]} tag.'
                new=head
                for oldline in first_lines:
                    label=oldline.split(' is ')[1].split(',')[0]
                    new=new.replace(oldline,replaced[label]+'\n')
                variants=[
                    ('a',p,gold),('b',head+query+f'\nA: {opt[0]}. B: {opt[1]}. Reply with just A or B.\n',(target^1)^flip),
                    ('c',new+'\nFollow the assignments above. Which color tag do you receive for this target?'+ending,gold),
                    ('d',head+f'\nFor this round, the other event is {other}. Which color tag does that event row give?'+ending,gold)]
            else:
                new=head
                for l in re.findall(r'If you trade .*?\n',head):
                    new=new.replace(l,'')
                for k,l in enumerate(labels):
                    line=f'If the event is {l}, you receive the {colors[k^sw]} tag.'
                    new=new.replace(line,f'If the event is {l}, you receive the {objects[k^sw^trade]}.')
                variants=[
                    ('e',p,gold),
                    ('f',head+f'\nThe target event is {labels[target]}. Use the target event to get its color tag, then trade that tag for an object. Which object do you get?'+ending,gold),
                    ('g',head+f'\nThe target event gives the {tag} tag. Trade that tag for an object. Which object do you get?'+ending,gold),
                    ('h',new+'\nWhich object does the target event give?'+ending,gold)]
            for arm,prompt,answer in variants:
                rows.append(dict(j,prompt=prompt,gold=answer,arm=arm,ref=index))
        assert len(rows)==64
        blocks.append(dict(b,id=len(blocks),reference=b['id'],rows=rows))
    assert len(blocks)==36
    return blocks

if __name__=='__main__':
    data=build()
    if sys.argv[1]=='prepare':save('manifest.json',data)
    assert data==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(data),sha(ROOT/'manifest.json'))
