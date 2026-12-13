from pathlib import Path
import hashlib
import json
import sys
from itertools import product

ROOT=Path(__file__).resolve().parent
OLD=next(ROOT.parent.glob('v177_*'))
V81=next(ROOT.parent.glob('v081_*'))
SEED=1801213
START='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
AUDIO='<|audio_bos|><|AUDIO|><|audio_eos|>'
PAIRS=[(('dog','cat'),('puppy','kitten'),('bark','meow')),
       (('cow','sheep'),('calf','lamb'),('moo','bleat')),
       (('pig','frog'),('piglet','tadpole'),('oink','croak'))]
BITS=(0,1)


def sha(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
        return h.hexdigest()


def save(name,obj):
    with (ROOT/name).open('x') as f:
        f.write(json.dumps(obj,separators=(',',':'))+'\n')


def questions(pair, target, mode, clip):
    names,babies,calls=PAIRS[pair]
    target_text=names[target] if mode=='text' else AUDIO
    waves=[] if mode=='text' else [dict(path=clip['path'],sha=clip['sha'],mute=mode=='mute')]
    rows=[]
    for kind,opts in zip('ABCR',(babies,calls,('bell','flute'),names)):
        cases=([(None,None)] if kind in 'ABR' else [])+([] if kind=='R' else list(product(BITS,repeat=2)))
        for (switch,order),flip in product(cases,BITS):
            p=START+dict(A='Use the vocabulary of this fictional game. The names for baby animals may differ from normal English.\n',
                         B='This game has its own dictionary. The words for animal calls can differ from standard English.\n',
                         C='Use the following signal assignments for this game.\n',R='')[kind]
            if kind!='R':
                for idx in (order or 0,1-(order or 0)):
                    val='unspecified' if switch is None else opts[idx^switch]
                    name=names[idx]
                    p+=dict(A=f'Game word for a baby {name}: {val}.\n',
                            B=f'The call of the {name} has the game name {val}.\n' if switch is not None else f'The term for the call of the {name} is unspecified.\n',
                            C=f'Signal assigned to {name}: {val}.\n')[kind]
            p+=f'Target animal: {target_text}\n'
            p+=dict(A='In this game, what is the word for a baby of the target animal?',
                    B='According to this game, which word names the call of the target animal?',
                    C='Which signal is assigned to the target animal?',R='Which animal made the sound?')[kind]
            if mode=='text' and kind=='R':
                p=p.replace('Which animal made the sound?', 'Which animal is the target?')
            p+=f'\nA: {opts[flip]}. B: {opts[1-flip]}. Reply with just A or B.\n'
            rows.append(dict(kind=kind,switch=switch,order=order,flip=flip,prompt=p,waves=waves))
    assert len(rows)==30
    return rows


def build():
    assert sha(V81/'manifest.json')=='1fcebc8f1846a823ba29fb90b79450f25e6607004a7579dc930af15951281a09'
    clips={}
    for x in sorted(json.loads((V81/'manifest.json').read_bytes()),key=lambda r:r['id']):
        clips.setdefault(x['source'],dict(id=x['id'],category=x['category'],source=x['source'],
                        path=x['paths']['sound'],sha=x['sha']['sound']))
    blocks=[]
    for pair,(names,_,_) in enumerate(PAIRS):
        for t,name in enumerate(names):
            subset=[c for c in clips.values() if c['category']==name]
            for mode,clip in [('text',None)]+([('mute',subset[0])] if t==0 else [])+[('sound',c) for c in subset]:
                blocks.append(dict(id=len(blocks),pair=pair,target=t,mode=mode,clips=[] if clip is None else [clip],
                                   rows=questions(pair,t,mode,clip)))
    assert len(blocks)==163
    return blocks


if __name__=='__main__':
    blocks=build()
    if sys.argv[1]=='prepare':
        save('manifest.json',blocks)
    assert json.loads((ROOT/'manifest.json').read_bytes())==blocks
    print(sha(ROOT/'manifest.json'),len(blocks),sum(len(b['rows']) for b in blocks))
