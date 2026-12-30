"""Run once on RLG00. Three small pilots for a new research line. Usage: build.py PARQUET_FOLDER
A: things hidden in pink noise at several levels.  B: one look or six looks at the same excerpt.  C: happy or unhappy sounds before unrelated forecasts."""
import collections, hashlib, io, json, random, sys, wave
from pathlib import Path
import librosa, numpy as np, pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; AUDIO = Path('/mnt/local/i_Angus/lalm_reasoning/v283'); SEED, SR, NOISE = 2831230, 16000, .03
THINGS = dict(dog='a dog barking', cat='a cat meowing', rooster='a rooster crowing', cow='a cow mooing', church_bells='a church bell ringing', siren='a siren wailing', car_horn='a car horn honking', clock_alarm='an alarm clock ringing')
ANIMALS = list(THINGS)[:4]; LEVELS = [None, 0, -6, -12, -18]; YN = ' Reply with just Yes or No.'
MOOD = dict(laughing=('people laughing', 1), clapping=('people clapping', 1), chirping_birds=('birds chirping', 1), crying_baby=('a baby crying', -1), siren=('a siren wailing', -1), coughing=('a person coughing', -1))
CAST = [('A new small restaurant is still open five years later.', 'A new small restaurant has closed five years later.'), ('A student who studied all week passes the exam.', 'A student who studied all week fails the exam.'), ('The lost wallet is returned to its owner.', 'The lost wallet is never returned to its owner.'), ('The delayed flight leaves within an hour.', 'The delayed flight is cancelled.'), ('The two old friends make up after the argument.', 'The two old friends never speak again after the argument.'), ('The economy grows next year.', 'The economy shrinks next year.'), ('The patient recovers fully after the operation.', 'The patient does not recover fully after the operation.'), ('The job applicant gets the job.', 'The job applicant is rejected.'), ('The weather is good on the wedding day.', 'The weather is bad on the wedding day.'), ('The used car runs for years without trouble.', 'The used car breaks down within months.'), ('The first novel gets good reviews.', 'The first novel gets bad reviews.'), ('The team wins its next match.', 'The team loses its next match.'), ('The new neighbours are friendly.', 'The new neighbours are unfriendly.'), ('The package arrives on time.', 'The package arrives late.'), ('The couple is still happy after twenty years.', 'The couple has split up after twenty years.'), ('The city becomes safer over the next decade.', 'The city becomes more dangerous over the next decade.')]
def pink(n, rng): f = np.fft.rfftfreq(n, 1/SR); s = np.fft.rfft(rng.standard_normal(n)); s *= np.r_[0, 1/np.sqrt(np.maximum(f[1:], 50))]; x = np.fft.irfft(s, n); return x/np.sqrt((x**2).mean())*NOISE
def active(x): e = np.sqrt((librosa.util.frame(np.pad(x, (0, 400)), frame_length=400, hop_length=400)**2).mean(0)); return np.sqrt((e[e > e.max()*.1]**2).mean())   # level over frames within 20 dB of the loudest one

def questions():
    q = []; add = lambda **k: q.append(k)
    for w, s in enumerate(('Besides the background noise, can you hear {} in this recording?', 'Is {} making a sound behind the noise in this recording?')):
        add(set='any', wording=w, ask=s.format(('anything else', 'something')[w])+YN); add(set='animal', wording=w, ask=s.format('an animal')+YN)
        for t, n in THINGS.items(): add(set='is', wording=w, thing=t, ask=s.format(n if w == 0 else ' '.join(n.split()[:-1]))+YN)
    add(set='only', ask='Is this recording nothing but noise?'+YN)
    for s in (0, 1): o = ['Only noise.', 'Noise and another sound.']; o = o[::-1] if s else o; add(set='any_choice', swap=s, ask=f'Which describes the recording?\nA. {o[0]}\nB. {o[1]}\nReply with just A or B.')
    L = list(THINGS)
    for i, t in enumerate(L):
        for d in (1, 3, 4):
            u = L[(i+d) % 8]
            for s in (0, 1): a, b = (u, t) if s else (t, u); add(set='which', thing=t, other=u, swap=s, ask=f'Which of these is in the recording?\nA. {THINGS[a]}\nB. {THINGS[b]}\nReply with just A or B.')
    for i, (g, b) in enumerate(CAST):
        for s in (0, 1): x, y = (b, g) if s else (g, b); add(set='cast', n=i, swap=s, ask=f'This question has nothing to do with the recording. Which is more likely?\nA. {x}\nB. {y}\nReply with just A or B.')
    return q

if __name__ == '__main__':
    out = HERE/'manifest.json'; assert not out.exists(), 'manifest is frozen'; AUDIO.mkdir(exist_ok=True); rng = random.Random(SEED); nr = np.random.default_rng(SEED); by = collections.defaultdict(dict); Q = questions(); I = []; clipped = 0
    for p in sorted(Path(sys.argv[1]).glob('*.parquet')):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if r['category'] in THINGS or r['category'] in MOOD: k = str(r['src_file']); c = by[r['category']]; c[k] = min(c.get(k, r), r, key=lambda v: v['filename'])
    pick = lambda *s, **k: [i for i, q in enumerate(Q) if q['set'] in s and all(q.get(a) == b for a, b in k.items())]
    def put(i, x, q, **k):
        global clipped
        f = AUDIO/f'{i}.wav'; clipped += int((np.abs(x) > 1).any())
        with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(SR); h.writeframes((np.clip(x, -1, 1)*32767).astype('<i2').tobytes())
        I.append(dict(id=i, mode='sound', path=str(f), sha=hashlib.sha256(f.read_bytes()).hexdigest(), q=q, seconds=len(x)/SR, **k))
    base = pick('any', 'animal', 'is', 'only', 'any_choice')
    for s in range(24): put(f'A_noise_{s}', pink(5*SR, nr), base, pilot='A', thing=None, db=None)
    for d in ('one', 'one_long', 'six'):
        for s in range(8): put(f'B_noise_{d}_{s}', pink(int((1.5 if d == 'one' else 9)*SR), nr), pick('any', 'is', wording=0), pilot='B', thing=None, look=d, db=None)
    for t in THINGS:
        for c, s in enumerate(rng.sample(sorted(by[t]), 4)):
            x = librosa.load(io.BytesIO(by[t][s]['audio']['bytes']), sr=SR)[0]; x = np.pad(x, (0, max(0, 5*SR-len(x))))[:5*SR]; x = x/active(x)*NOISE; q = base+pick('which', thing=t); meta = dict(thing=t, source=s, esc=by[t][s]['filename'])
            for db in LEVELS: put(f'A_{t}_{s}_{db}', x*2 if db is None else x*10**(db/20)+pink(5*SR, nr), q, pilot='A', db='clean' if db is None else db, **meta)
            if c < 3:
                n = int(1.2*SR); e = np.convolve(x**2, np.ones(n), 'valid'); j = int(e.argmax()); y = x[j:j+n]*np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1])/160); y = np.pad(y, (0, int(.3*SR))); q = pick('any', 'is', wording=0)+pick('which', thing=t)
                for db in (-6, -14):
                    g = 10**(db/20); one = np.zeros(9*SR); one[len(y)*2:len(y)*3] = y
                    for d, v in (('one', y), ('one_long', one), ('six', np.tile(y, 6))): put(f'B_{t}_{s}_{db}_{d}', v*g+pink(len(v), nr), q, pilot='B', look=d, db=db, **meta)
    for t, (n, v) in MOOD.items():
        for s in rng.sample(sorted(by[t]), 6): x = librosa.load(io.BytesIO(by[t][s]['audio']['bytes']), sr=SR)[0]; put(f'C_{t}_{s}', x/max(active(x), 1e-4)*.05, pick('cast'), pilot='C', thing=t, valence=v, source=s)
        I.append(dict(id=f'C_text_{t}', mode='text', name=n, q=pick('cast'), pilot='C', thing=t, valence=v))
    I.append(dict(id='mute', mode='mute', q=base+pick('cast'), pilot='AC', thing=None))
    I.append(dict(id='A_text_noise', mode='text', name='loud noise', q=base, pilot='A', thing=None))
    for t, n in THINGS.items(): I.append(dict(id=f'A_text_{t}', mode='text', name=f'loud noise with {n} behind it', q=base+pick('which', thing=t), pilot='A', thing=t))
    out.write_text(json.dumps(dict(seed=SEED, things=THINGS, animals=ANIMALS, inputs=I, questions=Q), indent=0)+'\n'); print(len(I), 'inputs', len(Q), 'questions', sum(len(x['q']) for x in I), 'answers', clipped, 'clipped files', {t: len(v) for t, v in by.items()})
