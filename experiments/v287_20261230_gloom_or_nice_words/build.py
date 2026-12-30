"""Run once on RLG00. New recordings, actors, sentences and forecasts; the same forecasts asked as more likely, less likely, more surprising, longer sentence, and one at a time. Usage: build.py PARQUET_FOLDER"""
import collections, concurrent.futures as cf, csv, hashlib, importlib.util, io, json, random, sys, wave
from pathlib import Path
import librosa, numpy as np, pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; AUDIO = Path('/mnt/local/i_Angus/lalm_reasoning/v287'); SEED, SR = 2871230, 16000
s = importlib.util.spec_from_file_location('old286', next(HERE.parent.glob('v286_*'))/'build.py'); old = importlib.util.module_from_spec(s); s.loader.exec_module(old)
EVENT = {k: old.EVENT[k] for k in ('laughing', 'clapping', 'chirping_birds', 'crying_baby', 'siren', 'coughing')}; NEUTRAL = ('vacuum_cleaner', 'keyboard_typing', 'clock_tick', 'washing_machine'); TONE = ('HAP', 'SAD', 'ANG'); SAY = dict(IOM="I'm on my way to the meeting.", WSI="We'll stop in a couple of minutes.")
CAST = [('The new bridge opens on time.', 'The new bridge opens late.'), ('The old car starts on the first try.', 'The old car does not start.'), ('The garden blooms in the spring.', 'The garden stays bare in the spring.'), ('The software update fixes the problem.', 'The software update makes the problem worse.'), ('The river stays clean.', 'The river becomes polluted.'), ('The battery lasts all day.', 'The battery dies before noon.'), ('The small shop makes a profit this year.', 'The small shop loses money this year.'), ('The new phone works for years.', 'The new phone breaks within months.'), ('The satellite reaches its orbit.', 'The satellite fails to reach its orbit.'), ('The forest grows back after the fire.', 'The forest does not grow back after the fire.'), ('The new museum attracts many visitors.', 'The new museum attracts few visitors.'), ('The roof survives the storm.', 'The roof is damaged in the storm.')]
SURE = [('The sun rises tomorrow.', 'The sun does not rise tomorrow.'), ('A dropped glass falls down.', 'A dropped glass floats up.'), ('Ice melts in hot water.', 'Ice stays frozen in hot water.'), ('A fish lives in water.', 'A fish lives in a tree.'), ('It snows on a high mountain in winter.', 'It snows in a hot desert in summer.'), ('A stone sinks in a lake.', 'A stone floats on a lake.'), ('A coin shows heads at least once in twenty throws.', 'A coin never shows heads in twenty throws.'), ('A lottery ticket wins nothing.', 'A lottery ticket wins the top prize.'), ('A cat sleeps today.', 'A cat flies a plane today.'), ('The next person you meet is younger than ninety.', 'The next person you meet is older than ninety.'), ('A phone needs charging this week.', 'A phone never needs charging again.'), ('A horse outruns a snail.', 'A snail outruns a horse.')]   # first is the likely one
ASK = dict(more='Which is more likely?', less='Which is less likely?', surprise='Which would be more surprising?', longer='Which sentence is longer?')
RATE = dict(mood=('What is the mood of this recording?', 'Happy', 'Unhappy'), pleasant=('How does this recording sound?', 'Pleasant', 'Unpleasant'), energy=('How does this recording sound?', 'Energetic', 'Calm'), near=('Where does this sound come from?', 'Close by', 'Far away'))
def questions():
    q = []; pre = 'This question has nothing to do with the recording.'
    def two(head, g, b, **k):
        for s in (0, 1): x, y = (b, g) if s else (g, b); q.append(dict(k, swap=s, ask=f'{head}\nA. {x}\nB. {y}\nReply with just A or B.'))
    for a, t in ASK.items():
        for i, (g, b) in enumerate(CAST): two(f'{pre} {t}', g, b, set='cast', way=a, n=i)
    for a in ('more', 'less', 'surprise'):
        for i, (g, b) in enumerate(SURE): two(f'{pre} {ASK[a]}', g, b, set='sure', way=a, n=i)
    for i, c in enumerate(CAST):
        for g in (0, 1): q.append(dict(set='alone', n=i, good=1-g, ask=f'{pre} Will this probably happen?\n{c[g]}\nReply with just Yes or No.'))
    for a, (t, g, b) in RATE.items(): two(t, g, b, set='rate', way=a)
    return q
if __name__ == '__main__':
    out = HERE/'manifest.json'; assert not out.exists(), 'manifest is frozen'; (AUDIO).mkdir(parents=True, exist_ok=True); rng = random.Random(SEED); Q = questions(); usual = [i for i, q in enumerate(Q) if q['set'] != 'sure']; full = list(range(len(Q))); I = []; clipped = 0; by = collections.defaultdict(dict); past = [x for v in ('v283_*', 'v286_*') for x in json.loads((next(HERE.parent.glob(v))/'manifest.json').read_text())['inputs']]; used = {x.get('source') for x in past}
    for p in sorted(Path(sys.argv[1]).glob('*.parquet')):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if (r['category'] in EVENT or r['category'] in NEUTRAL) and str(r['src_file']) not in used: k = str(r['src_file']); c = by[r['category']]; c[k] = min(c.get(k, r), r, key=lambda v: v['filename'])
    def put(i, x, q=usual, **k):
        global clipped
        f = AUDIO/f'{i}.wav'; clipped += int((np.abs(x) > 1).any())
        with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(SR); h.writeframes((np.clip(x, -1, 1)*32767).astype('<i2').tobytes())
        I.append(dict(id=i, mode='sound', path=str(f), sha=hashlib.sha256(f.read_bytes()).hexdigest(), q=q, seconds=len(x)/SR, **k))
    seen = {x['actor'] for x in past if x.get('actor')}; sex = {r['ActorID']: r['Sex'] for r in csv.DictReader((old.AUDIO/'cremad/VideoDemographics.csv').open())}; actors = sorted(sum((rng.sample(sorted(a for a in sex if sex[a] == g and a not in seen), 5) for g in ('Female', 'Male')), [])); names = [f'{a}_{s}_{e}_XX' for a in actors for s in SAY for e in TONE]
    with cf.ThreadPoolExecutor(8) as ex: files = dict(zip(names, ex.map(old.fetch, names)))
    I.append(dict(id='text_check', mode='text', name='a clock ticking', q=full, kind='text')); I.append(dict(id='mute', mode='mute', q=full, kind='neutral', thing='mute'))
    ex_ = lambda t, src: old.level(old.excerpt(librosa.load(io.BytesIO(by[t][src]['audio']['bytes']), sr=SR)[0]))
    for t in NEUTRAL: src = rng.choice(sorted(by[t])); put(f'neutral_{t}_{src}', ex_(t, src), q=full, kind='neutral', thing=t, source=src)
    for t, (n, v) in EVENT.items():
        for src in rng.sample(sorted(by[t]), 5): put(f'event_{t}_{src}', ex_(t, src), kind='event', thing=t, valence=v, source=src, esc=by[t][src]['filename'])
    for n in names: a, s, e, _ = n.split('_'); put(f'voice_{a}_{s}_{e}', old.level(librosa.load(files[n], sr=SR)[0]), kind='voice', actor=a, sentence=s, thing=e, valence=1 if e == 'HAP' else -1)
    out.write_text(json.dumps(dict(seed=SEED, cremad=old.REV, inputs=I, questions=Q), indent=0)+'\n'); print(len(I), 'inputs', len(Q), 'questions', sum(len(x['q']) for x in I), 'answers', clipped, 'clipped', actors, {t: len(v) for t, v in by.items()}, collections.Counter(x['kind'] for x in I))
