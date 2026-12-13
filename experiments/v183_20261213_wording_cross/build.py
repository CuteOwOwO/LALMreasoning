from pathlib import Path
from itertools import product
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent
OLD=next(ROOT.parent.glob('v177_*'))
V180=next(ROOT.parent.glob('v180_*'))
SEED=1831213
START='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
PAIRS=[(('dog','cat'),('puppy','kitten'),('bark','meow')),
       (('cow','sheep'),('calf','lamb'),('moo','bleat')),
       (('pig','frog'),('piglet','tadpole'),('oink','croak')),
       (('horse','duck'),('foal','duckling'),('neigh','quack')),
       (('goat','chicken'),('kid','chick'),('bleat','cluck')),
       (('lion','mouse'),('cub','pup'),('roar','squeak'))]
FIELDS={'A':'baby name','B':'call name','C':'code word'}
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):
    with (ROOT/name).open('x') as f:
        f.write(json.dumps(obj,separators=(',',':'))+'\n')

def prompt(names,opts,t,kind,style,s,o,f):
    a,b,c=style
    field=FIELDS[kind]
    intro=('Use the vocabulary of this fictional game. The names for baby animals may differ from normal English.' if kind=='A' else
           'This game has its own dictionary. The words for animal calls can differ from standard English.')
    if a=='1':
        intro=f'Use the game dictionary below. Each animal has a "{field}" entry that may differ from normal English.'
    lines=[intro]
    for i in [o,1-o]:
        n,v=names[i],opts[i^s]
        line=f'Game word for a baby {n}: {v}.' if kind=='A' else f'The call of the {n} has the game name {v}.'
        if b=='1':
            line=f'The {field} for the {n} in this game is {v}.'
        lines.append(line)
    lines.append('Target animal: '+names[t])
    ask=('In this game, what is the word for a baby of the target animal?' if kind=='A' else
         'According to this game, which word names the call of the target animal?')
    if c=='1':
        ask=f'Which word is listed as the "{field}" for the target animal in the game dictionary?'
    lines.extend([ask,f'A: {opts[f]}. B: {opts[1-f]}. Reply with just A or B.'])
    return START+'\n'.join(lines)+'\n'

def build():
    assert sha(V180/'manifest.json')=='9d5b34f090710f24ec01c9e8f3c22282decbc040e750cb769db9ba84bf22d282'
    old={j['prompt'] for b in json.loads((V180/'manifest.json').read_bytes()) if b['mode']=='text'
         for j in b['rows'] if j['kind'] in 'AB' and j['switch'] is not None}
    blocks=[]
    for style in [''.join(p) for p in product('01',repeat=3)]:
        for k,w in (product('ABC','AB') if style=='111' else [('A','A'),('B','B')]):
            for pair,(names,babies,calls) in enumerate(PAIRS):
                opts=babies if w=='A' else calls
                rows=[]
                for t,s,o,f in product(range(2),repeat=4):
                    p=prompt(names,opts,t,k,style,s,o,f)
                    if pair<3 and style=='000':
                        old.remove(p)
                    rows.append(dict(target=t,switch=s,order=o,flip=f,prompt=p,waves=[]))
                blocks.append(dict(id=len(blocks),pair=pair,style=style,kind=k,words=w,mode='text',clips=[],rows=rows))
    assert not old and len(blocks)==120 and len({j['prompt'] for b in blocks for j in b['rows']})==1920
    return blocks

if __name__=='__main__':
    data=build()
    if sys.argv[1]=='prepare':
        save('manifest.json',data)
    assert data==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(data),sha(ROOT/'manifest.json'))
