from itertools import product
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ASSETS = Path('/mnt/local/i_Angus/lalm_reasoning/omni64')
ANIMALS = ('dog', 'cat', 'frog', 'bird')
MODES = ('sound', 'photo', 'text', 'tts', 'print')
SEED = 641210
TERMS = (('red','blue','north','south'), ('gold','silver','night','day'),
         ('tree','rock','right','left'), ('book','pen','cold','hot'),
         ('green','white','east','west'), ('sky','sea','up','down'),
         ('wood','iron','wet','dry'), ('black','pink','near','far'))
GROUPS = ((0,1),(0,2),(1,3),(2,3),(1,2),(0,3),(2,3),(0,1))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4<<20), b''):
            h.update(b)
    return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(',',':'))+'\n')
    tmp.replace(path)


def questions():
    qs = [dict(id='r0', prompt='What kind of animal does the input represent? Choose dog, cat, frog, or bird.', stem='The animal is a', labels=ANIMALS),
          dict(id='r1', prompt='Identify the source animal. Choose bird, frog, cat, or dog.', stem='The species is', labels=ANIMALS)]
    for e, family, inv in product(range(8), ('chain','set'), range(2)):
        u,v,x,y=TERMS[e]
        group=GROUPS[e]
        order=[(e+i)%4 for i in range(4)]
        if e%2:order.reverse()
        if family=='chain':
            table='; '.join(f'{ANIMALS[j]} -> {u if j in group else v}' for j in order)
            p=f'Follow these rules for the input animal. First table: {table}. Second table: {u} -> {x}; {v} -> {y}. What is the final label?'
        else:
            names=' and '.join(ANIMALS[j] for j in order if j in group)
            p=f'The club members are {names}. If the input animal belongs to the club, choose {x}. Otherwise choose {y}. Which label applies?'
        a,b=(y,x) if inv else (x,y)
        qs.append(dict(id=f'{family}_{e}_{inv}',prompt=p+f' Options: (A) {a}; (B) {b}. Answer A or B.',
                       stem='The correct option is',labels=('A','B'),family=family,program=e,inverse=inv,
                       gold={c:int((j not in group)^bool(inv)) for j,c in enumerate(ANIMALS)}))
    return qs
