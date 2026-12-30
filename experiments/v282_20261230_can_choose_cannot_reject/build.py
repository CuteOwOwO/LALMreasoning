"""Run once on RLG00. New sound classes, new recordings, matched yes/no and two-choice questions. Usage: build.py PARQUET_FOLDER"""
import collections, hashlib, json, random, sys
from pathlib import Path
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; AUDIO = Path('/mnt/local/i_Angus/lalm_reasoning/v282'); SEED, CLIPS = 2821230, 8
THINGS = dict(   # class: (typed name, "It is ...", four facts that only this thing has among the ten)
 helicopter=('a helicopter flying', 'a helicopter', ['It has a large rotor on top.', 'It can hover in one place in the air.', 'It lands on a helipad.', 'It has a small tail rotor to stop it from spinning.']),
 airplane=('an airplane flying', 'an airplane', ['It has two fixed wings.', 'It needs a long runway to take off.', 'It is boarded at an airport gate.', 'It carries hundreds of passengers across oceans.']),
 train=('a train passing by', 'a train', ['It runs on rails.', 'It stops at railway stations.', 'It is pulled by a locomotive.', 'It passes through railway crossings.']),
 chainsaw=('a chainsaw running', 'a chainsaw', ['It is used to cut down trees.', 'It has a chain with sharp teeth.', 'It is a tool used by lumberjacks.', 'It is used to saw logs into pieces.']),
 vacuum_cleaner=('a vacuum cleaner running', 'a vacuum cleaner', ['It sucks up dust.', 'It is used to clean carpets.', 'It has a dust bag or a dust container.', 'It picks up crumbs through a nozzle.']),
 washing_machine=('a washing machine running', 'a washing machine', ['It is used to wash clothes.', 'It needs laundry detergent.', 'It has a spin cycle.', 'It is loaded with dirty laundry.']),
 clock_tick=('a clock ticking', 'a clock', ['It has an hour hand.', 'It shows what time it is.', 'It has numbers from one to twelve on its face.', 'It has a minute hand.']),
 church_bells=('church bells ringing', 'a church bell', ['It hangs in a church tower.', 'It is rung to call people to Mass.', 'It is cast from bronze.', 'It has a clapper that strikes it from the inside.']),
 rooster=('a rooster crowing', 'a rooster', ['It is a male chicken.', 'It is known for waking people up at dawn.', 'It has a red comb on its head.', 'Its female partner is a hen.']),
 crow=('a crow cawing', 'a crow', ['It is a wild bird with black feathers.', 'It is often a symbol of death in stories.', 'A group of them is called a murder.', 'It is closely related to ravens.']))
NOBODY = ['It is a kind of fruit.', 'It lives at the bottom of the sea.', 'It is a string instrument.', 'It is worn on the feet.', 'It is a flower.', 'It is a kind of fish.', 'It is made of ice.', 'It is eaten for breakfast.']
YN = ['Think of the thing that makes the sound in the recording. Is this statement true of it? "{}" Reply with just Yes or No.', 'Does the following describe the thing that makes the sound in the recording? "{}" Reply with just Yes or No.']
AB = 'Think of the thing that makes the sound in the recording. Which statement is true of it?\nA. {}\nB. {}\nReply with just A or B.'

def questions():
    q = [dict(kind='fact', owner=t, n=n, wording=w, ask=YN[w].format(s)) for t in THINGS for n, s in enumerate(THINGS[t][2]) for w in (0, 1)]
    q += [dict(kind='isa', owner=t, wording=w, ask=YN[w].format(f'It is {THINGS[t][1]}.')) for t in THINGS for w in (0, 1)]
    q += [dict(kind='nobody', n=n, wording=w, ask=YN[w].format(s)) for n, s in enumerate(NOBODY) for w in (0, 1)]
    for t in THINGS:   # every fact of another thing meets one fact of t, in both orders
        others = [(o, n) for o in THINGS if o != t for n in range(4)]
        for i, (o, n) in enumerate(others):
            m = (i+i//4) % 4; a, b = THINGS[t][2][m], THINGS[o][2][n]
            q += [dict(kind='choice', about=t, own=m, owner=o, n=n, swap=s, ask=AB.format(*((b, a) if s else (a, b)))) for s in (0, 1)]
    return q

if __name__ == '__main__':
    out = HERE/'manifest.json'; assert not out.exists(), 'manifest is frozen'; AUDIO.mkdir(exist_ok=True); rng = random.Random(SEED); by = collections.defaultdict(dict)
    for p in sorted(Path(sys.argv[1]).glob('*.parquet')):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if r['category'] in THINGS: k = str(r['src_file']); c = by[r['category']]; c[k] = min(c.get(k, r), r, key=lambda v: v['filename'])
    I = [dict(id='mute', mode='mute', thing=None), dict(id='generic', mode='generic', thing=None, name='something making a sound')]
    for t in THINGS:
        I.append(dict(id=f'text_{t}', mode='text', thing=t, name=THINGS[t][0]))
        for s in rng.sample(sorted(by[t]), CLIPS):
            r = by[t][s]; f = AUDIO/f'{t}_{s}.wav'; f.write_bytes(r['audio']['bytes']); I.append(dict(id=f'sound_{t}_{s}', mode='sound', thing=t, source=s, esc=r['filename'], path=str(f), sha=hashlib.sha256(r['audio']['bytes']).hexdigest()))
    Q = questions(); out.write_text(json.dumps(dict(seed=SEED, things=list(THINGS), inputs=I, questions=Q), indent=0)+'\n'); print(len(I), 'inputs', len(Q), 'questions', {t: len(v) for t, v in by.items()})
