from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ASSETS = Path('/mnt/local/i_Angus/lalm_reasoning/v081')
OLD = Path('/mnt/local/i_Angus/lalm_reasoning/omni64')
SEED = 811211
REVISION = 'f75b40e3da2003cdd6e1829b1f420ca70797c34e'
MODES = ('sound', 'text', 'tts')
# Stable, predeclared order; 40 clips in each category.
CONCEPTS = [
 ('dog','a dog barking',r'dogs?|pupp(?:y|ies)|canines?|bark\w*|woofs?'),
 ('pig','a pig oinking',r'pigs?|oink\w*|swine'),
 ('cow','a cow mooing',r'cows?|cattle|moo\w*'),
 ('frog','a frog croaking',r'frogs?|croak\w*|ribbits?'),
 ('cat','a cat meowing',r'cats?|kittens?|felines?|meow\w*|mews?'),
 ('sheep','a sheep bleating',r'sheep|lambs?|bleat\w*|baa\w*'),
 ('chirping_birds','birds chirping',r'birds?|chirp\w*|birdsong|tweet\w*'),
 ('rain','rain falling',r'rain\w*|downpour'),
 ('sea_waves','ocean waves',r'waves?|ocean|surf|sea'),
 ('crackling_fire','a fire crackling',r'fire|crackl\w*|flames?|burn\w*'),
 ('water_drops','water dripping',r'drips?|dripp\w*|droplets?|drops?'),
 ('wind','wind blowing',r'wind\w*|breeze|gusts?'),
 ('toilet_flush','a toilet flushing',r'toilet|flush\w*'),
 ('thunderstorm','thunder rumbling',r'thunder\w*|storm\w*'),
 ('crying_baby','a baby crying',r'bab(?:y|ies)|infant|cry\w*|sob\w*'),
 ('sneezing','someone sneezing',r'sneez\w*|achoo'),
 ('clapping','people clapping',r'clap\w*|applause'),
 ('coughing','someone coughing',r'cough\w*'),
 ('footsteps','someone walking',r'footsteps?|walking|steps?|footfalls?'),
 ('laughing','someone laughing',r'laugh\w*|giggl\w*|chuckl\w*'),
 ('snoring','someone snoring',r'snor\w*'),
 ('door_wood_knock','someone knocking on a door',r'knock\w*'),
 ('keyboard_typing','someone typing on a keyboard',r'typ\w*|keyboard|key\s+press\w*'),
 ('glass_breaking','glass breaking',r'glass|shatter\w*'),
 ('car_horn','a car horn honking',r'horns?|honk\w*'),
]
KEYS = [x[0] for x in CONCEPTS]
DESCRIPTIONS = dict((x[0],x[1]) for x in CONCEPTS)
NAMES = [('Kate','Steve'),('Tony','Peter'),('David','Ben'),('Joe','James')]
LETTERS = ['A','B','C','D']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20), b''): h.update(b)
    return h.hexdigest()

def write(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def candidates(key):
    i=KEYS.index(key)
    return [KEYS[(i+j)%len(KEYS)] for j in (0,1,7,13)]

def bank(key):
    cs=candidates(key); out=[]
    for j,order in enumerate([cs,cs[::-1]]):
        pre=('Which event does the input represent?' if j==0 else 'Identify the source or event in the input.')
        prompt=pre+' '+ ' '.join(f'({a}) {DESCRIPTIONS[c]};' for a,c in zip(LETTERS,order))+' Reply with just A, B, C, or D.'
        out.append(dict(id=f'r{j}',prompt=prompt,stem='',labels=LETTERS,order=order,gold=order.index(key)))
    other=cs[1]
    for e,names in enumerate(NAMES):
        for inv in (0,1):
            n0,n1=names[::(-1 if inv else 1)]
            events=[(key,n0),(other,n1)]
            if e%2: events.reverse()
            if e<2:
                pre='Two people are assigned to review recordings. '
                rule=' '.join(f'{n} reviews recordings of {DESCRIPTIONS[c]}.' for c,n in events)
                ask=' Who should review the event represented in the input?'
            else:
                pre='Use this new assignment for the current input. '
                rule=' '.join(f'Recordings of {DESCRIPTIONS[c]} are assigned to {n}.' for c,n in events)
                ask=' Which person is assigned to the event in the input?'
            prompt=pre+rule+ask+f' Reply with just the name: {names[0]} or {names[1]}.'
            out.append(dict(id=f'u{e}_{inv}',prompt=prompt,stem='',labels=names,gold=inv,program=e,inverse=inv))
    return out

FREE='Briefly identify the main source or event represented in this input.'
