from pathlib import Path
from itertools import product
from collections import defaultdict
import hashlib
import json
import random
import sys

ROOT = Path(__file__).resolve().parent
V81 = next(ROOT.parent.glob('v081_*'))
OLD = next(ROOT.parent.glob('v177_*'))
SEED = 1891214
START = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
AUDIO = '<|audio_bos|><|AUDIO|><|audio_eos|>'
EVENTS = [
    (('dog', 'dog barking'), ('cat', 'cat meowing')),
    (('cow', 'cow mooing'), ('sheep', 'sheep bleating')),
    (('pig', 'pig grunting'), ('frog', 'frog croaking')),
    (('door_wood_knock', 'door knocking'), ('coughing', 'coughing')),
    (('laughing', 'laughing'), ('footsteps', 'footsteps')),
    (('car_horn', 'car horn honking'), ('keyboard_typing', 'keyboard typing')),
]
BANKS = [(('red', 'blue'), ('cup', 'key')), (('green', 'gold'), ('book', 'coin'))]
QUESTIONS = [
    ('Which color tag belongs to the target event?',
     'What color tag do you get for the target event?'),
    ('There are exactly two events. Exclude the row for the target event and use the remaining row. Which color tag does that row give?',
     'First find the row for the target event. Now use the other event row, the one you did not find. What is its color tag?'),
    ('Use the target event to get its color tag, then trade that tag for an object. Which object do you get?',
     'Find the color tag for the target event and use the trade rules for that color. What object do you end up with?'),
]

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def save(name, obj):
    with (ROOT / name).open('x') as fp:
        json.dump(obj, fp, separators=(',', ':'))
        fp.write('\n')

def make_rows(pair, target, mode, clip):
    labels = [item[1] for item in EVENTS[pair]]
    shown = labels[target] if mode == 'text' else AUDIO
    waves = [] if mode == 'text' else [dict(path=clip['path'], sha=clip['sha'], mute=mode == 'mute')]
    rows = []
    for flip in range(2):
        opts = labels[::1-2*flip]
        content = f'Target event: {shown}\nIdentify the target event.'
        ending = f'\nA: {opts[0]}. B: {opts[1]}. Reply with just A or B.\n'
        rows.append(dict(op=-1,flip=flip,gold=target^flip,prompt=START+content+ending,waves=waves))
    for bank, op, wording, switch, trade, flip in product(range(2), range(3), range(2), range(2), range(2), range(2)):
        tags, objects = BANKS[bank]
        lines = ['Use the game assignments below.']
        for slot in (trade, 1-trade):
            lines.append(f'If the event is {labels[slot]}, you receive the {tags[slot^switch]} tag.')
        for slot in (switch, 1-switch):
            lines.append(f'If you trade the {tags[slot]} tag, you receive the {objects[slot^trade]}.')
        lines.extend([f'Target event: {shown}', QUESTIONS[op][wording]])
        opts = (objects if op == 2 else tags)[::1-2*flip]
        lines.append(f'A: {opts[0]}. B: {opts[1]}. Reply with just A or B.')
        gold = target ^ switch ^ flip ^ (trade if op == 2 else int(op == 1))
        rows.append(dict(bank=bank,op=op,wording=wording,switch=switch,trade=trade,flip=flip,gold=gold,
                         prompt=START+'\n'.join(lines)+'\n',waves=waves))
    return rows

def build():
    path = V81 / 'manifest.json'
    assert sha(path) == '1fcebc8f1846a823ba29fb90b79450f25e6607004a7579dc930af15951281a09'
    unique = {}
    for row in sorted(json.loads(path.read_bytes()), key=lambda r: r['id']):
        unique.setdefault(row['source'], row)
    by_category = defaultdict(list)
    for row in unique.values():
        by_category[row['category']].append(row)
    rng = random.Random(SEED)
    blocks = []
    for pair, events in enumerate(EVENTS):
        for target, (name, _) in enumerate(events):
            candidates = by_category[name]
            held = [r for r in candidates if r['fold'] == 5]
            rest = [r for r in candidates if r['fold'] != 5]
            sample = held + rng.sample(rest, 16-len(held))
            for r in [None, *sample]:
                clip = None if r is None else dict(id=r['id'],source=r['source'],category=name,fold=r['fold'],path=r['paths']['sound'],sha=r['sha']['sound'])
                for mode in (['text'] if clip is None else ['sound'] if r is not sample[0] or target else ['mute','sound']):
                    blocks.append(dict(id=len(blocks),pair=pair,target=target,category=name,mode=mode,
                                       clips=[] if clip is None else [clip],rows=make_rows(pair,target,mode,clip)))
    assert len(blocks)==210 and all(len(b['rows'])==98 for b in blocks)
    assert len({b['clips'][0]['source'] for b in blocks if b['mode']=='sound'})==192
    return blocks

if __name__=='__main__':
    data=build()
    if sys.argv[1]=='prepare':save('manifest.json',data)
    assert data==json.loads((ROOT/'manifest.json').read_bytes())
    print(len(data),sha(ROOT/'manifest.json'))
