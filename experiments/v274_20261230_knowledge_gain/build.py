"""Frozen design for v274: unrelated animal facts asked about the same concept in different input forms."""
import json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
V81 = next(HERE.parent.glob('v081_*'))
SEED = 2741230
ANIMALS = ['dog', 'pig', 'cow', 'frog', 'cat', 'sheep', 'chirping_birds']
CODE = dict(zip('DPCFKSB', ANIMALS))
# statement, animals for which it is true (D dog, P pig, C cow, F frog, K cat, S sheep, B bird)
FACTS = [
 ('It has four legs.', 'DPCFKS'), ('It has feathers.', 'B'), ('It lays eggs.', 'FB'), ('It is a mammal.', 'DPCKS'),
 ('It is an amphibian.', 'F'), ('It has hooves.', 'PCS'), ('It is commonly raised on farms for meat.', 'PCS'), ('It can fly.', 'B'),
 ('It chews its cud.', 'CS'), ('It has a beak.', 'B'), ('It can absorb oxygen through its skin.', 'F'), ('It gives birth to live young.', 'DPCKS'),
 ('It is cold-blooded.', 'F'), ('It is descended from the wild boar.', 'P'), ('It is often trained to guard houses.', 'D'), ('It has retractable claws.', 'K'),
 ('It produces wool.', 'S'), ('Its babies are called puppies.', 'D'), ('Its babies are called kittens.', 'K'), ('Its babies are called calves.', 'C'),
 ('Its babies are called piglets.', 'P'), ('Its babies are called lambs.', 'S'), ('Its babies are called tadpoles.', 'F'), ('Its babies are called chicks.', 'B'),
 ('Its meat is called pork.', 'P'), ('Its meat is called beef.', 'C'), ('Its meat is called mutton.', 'S'), ('It is famous for hunting mice.', 'K'),
 ('It builds nests in trees.', 'B'), ('It catches insects with a long sticky tongue.', 'F'), ('It goes through metamorphosis.', 'F'), ('It is the main source of milk sold in supermarkets.', 'C'),
 ('It is descended from wolves.', 'D'), ('It has a backbone.', 'DPCFKSB'), ('It has lungs as an adult.', 'DPCFKSB'), ('It is an insect.', ''),
 ('It has gills as an adult.', ''), ('It has a stomach with four chambers.', 'CS'), ('It belongs to the same family as lions.', 'K'), ('It is sheared every year.', 'S'),
 ('It is commonly taken for walks on a leash.', 'D'), ('It wallows in mud to cool down.', 'P'), ('It has hollow bones.', 'B'), ('It is warm-blooded.', 'DPCKSB'),
 ('It usually lands on its feet when it falls.', 'K'), ('It has a wishbone.', 'B'), ('It has six legs.', ''), ('It is a reptile.', ''),
]
IS_A = ['a dog', 'a pig', 'a cow', 'a frog', 'a cat', 'a sheep', 'a bird']
# Answerable only by listening. The typed name carries no answer, so the one-number law should FAIL here.
HEARD = ['The recording is loud.', 'The recording has background noise.', 'The sound is high-pitched.', 'More than one animal can be heard.',
         'The sound repeats several times.', 'The recording was made outdoors.', 'The sound starts right away.', 'The animal sounds distressed.']
ASK = [
 'Think of the animal behind the target event. Is this statement true of it? "{}" Reply with just Yes or No.',
 'Does the following describe the animal that makes the target event? "{}" Reply with just Yes or No.',
 'Think of the animal behind the target event. Is this statement false for it? "{}" Reply with just Yes or No.',
]

def questions():
    out = []
    for i, (s, _) in enumerate(FACTS):
        out += [dict(kind='fact', prop=i, wording=w, ask=ASK[w].format(s)) for w in range(3)]
    for i, n in enumerate(IS_A):
        out += [dict(kind='isa', prop=i, wording=w, ask=ASK[w].format(f'It is {n}.')) for w in range(2)]
    out += [dict(kind='heard', prop=i, wording=w, ask=ASK[w].format(s)) for i, s in enumerate(HEARD) for w in range(2)]
    return out

def truth(prop, wording, animal):
    yes = animal in [CODE[c] for c in FACTS[prop][1]]
    return yes != (wording == 2)

def inputs(n_sound=16, n_tts=4):
    rng = random.Random(SEED)
    rows = sorted(json.loads((V81/'manifest.json').read_text(encoding='utf-8')), key=lambda r: r['id'])
    out = [dict(id='mute', mode='mute', animal=None), dict(id='noise', mode='noise', animal=None), dict(id='generic', mode='generic', animal=None)]
    for a in ANIMALS:
        out.append(dict(id=f'text_{a}', mode='text', animal=a))
        by = {}
        for r in rows:
            if r['category'] == a: by.setdefault(r['source'], r)
        picks = rng.sample(sorted(by), n_sound)
        out += [dict(id=f"sound_{by[s]['id']}", mode='sound', animal=a, source=s, fold=by[s]['fold'],
                     path=by[s]['paths']['sound'], sha=by[s]['sha']['sound']) for s in picks]
        out += [dict(id=f"tts_{by[s]['id']}", mode='tts', animal=a, source=s, voice=by[s]['voice'],
                     path=by[s]['paths']['tts'], sha=by[s]['sha']['tts']) for s in picks[:n_tts]]
    return out

if __name__ == '__main__':
    m = dict(seed=SEED, inputs=inputs(), questions=questions(),
             truth={a: [truth(q['prop'], q['wording'], a) if q['kind'] == 'fact' else ANIMALS[q['prop']] == a if q['kind'] == 'isa' else None for q in questions()] for a in ANIMALS})
    p = HERE/'manifest.json'
    assert not p.exists(), 'manifest is frozen'
    p.write_text(json.dumps(m, ensure_ascii=False, indent=0) + '\n', encoding='utf-8', newline='\n')
    print(len(m['inputs']), 'inputs', len(m['questions']), 'questions')
