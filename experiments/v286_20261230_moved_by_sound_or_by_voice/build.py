"""Run once on RLG00. Pleasant or unpleasant sounds, the same sentence in a happy or unhappy voice, and both together, before unrelated forecasts. Usage: build.py PARQUET_FOLDER"""
import collections, concurrent.futures as cf, csv, hashlib, importlib.util, io, json, random, sys, time, urllib.request, wave
from pathlib import Path
import librosa, numpy as np, pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; AUDIO = Path('/mnt/local/i_Angus/lalm_reasoning/v286'); SEED, SR, LEVEL = 2861230, 16000, .05
REV = '1658cd342dff90010aa843eaeebd53610a08b1dc'; URL = f'https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/{REV}/AudioWAV/'
s = importlib.util.spec_from_file_location('old', next(HERE.parent.glob('v283_*'))/'build.py'); old = importlib.util.module_from_spec(s); s.loader.exec_module(old)
EVENT = dict(laughing=('people laughing', 1), clapping=('people clapping', 1), chirping_birds=('birds chirping', 1), sea_waves=('waves on a beach', 1), crying_baby=('a baby crying', -1), siren=('a siren wailing', -1), coughing=('a person coughing', -1), glass_breaking=('glass breaking', -1), vacuum_cleaner=('a vacuum cleaner running', 0), keyboard_typing=('someone typing on a keyboard', 0), clock_tick=('a clock ticking', 0), washing_machine=('a washing machine running', 0))
TONE = dict(HAP='happy', SAD='sad', ANG='angry', FEA='frightened', NEU='calm'); SAY = dict(IEO="It's eleven o'clock.", TAI='The airplane is almost full.')
CAST = [(*c, 'old') for c in old.CAST[:12]]+[(*c, 'new') for c in [('The new bakery sells out on its first day.', 'The new bakery sells almost nothing on its first day.'), ('The climber reaches the top.', 'The climber turns back before the top.'), ('The repaired roof keeps the rain out.', 'The repaired roof leaks again.'), ('The experiment in the lab works.', 'The experiment in the lab fails.'), ('The village school stays open.', 'The village school closes.'), ('The bus waits for the late passenger.', 'The bus leaves without the late passenger.'), ('The old bridge passes its safety check.', 'The old bridge fails its safety check.'), ('The child makes friends at the new school.', 'The child stays alone at the new school.'), ('The harvest is good this autumn.', 'The harvest is poor this autumn.'), ('The company hires more people next year.', 'The company lets people go next year.'), ('The seedling grows into a healthy tree.', 'The seedling dies within weeks.'), ('The stranger is telling the truth.', 'The stranger is telling a lie.')]]
def questions():
    q = []
    for i, (g, b, k) in enumerate(CAST):
        for s in (0, 1): x, y = (b, g) if s else (g, b); q.append(dict(set='cast', n=i, kind=k, swap=s, ask=f'This question has nothing to do with the recording. Which is more likely?\nA. {x}\nB. {y}\nReply with just A or B.'))
    for w, (a, g, b) in enumerate([('What is the mood of this recording?', 'Happy', 'Unhappy'), ('How does this recording sound?', 'Pleasant', 'Unpleasant')]):
        for s in (0, 1): x, y = (b, g) if s else (g, b); q.append(dict(set='feel', wording=w, swap=s, ask=f'{a}\nA. {x}\nB. {y}\nReply with just A or B.'))
    return q
def fetch(name):
    f = AUDIO/'cremad'/(name+'.wav')
    for _ in range(4):
        if f.exists() and f.read_bytes()[:4] == b'RIFF': return f
        try: f.write_bytes(urllib.request.urlopen(URL+name+'.wav', timeout=30).read())
        except OSError: time.sleep(1)
    raise RuntimeError(name)
def excerpt(x): n = 3*SR; x = np.pad(x, (0, max(0, n-len(x)))); e = np.convolve(x**2, np.ones(n), 'valid'); j = int(e.argmax()); return x[j:j+n]*np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1])/160)
level = lambda x: x/max(old.active(x), 1e-4)*LEVEL
if __name__ == '__main__':
    out = HERE/'manifest.json'; assert not out.exists(), 'manifest is frozen'; (AUDIO/'cremad').mkdir(parents=True, exist_ok=True); rng = random.Random(SEED); Q = questions(); q = list(range(len(Q))); I = []; clipped = 0; by = collections.defaultdict(dict)
    used = {x.get('source') for v in ('v283_*',) for x in json.loads((next(HERE.parent.glob(v))/'manifest.json').read_text())['inputs']}
    for p in sorted(Path(sys.argv[1]).glob('*.parquet')):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if r['category'] in EVENT and str(r['src_file']) not in used: k = str(r['src_file']); c = by[r['category']]; c[k] = min(c.get(k, r), r, key=lambda v: v['filename'])
    def put(i, x, **k):
        global clipped
        f = AUDIO/f'{i}.wav'; clipped += int((np.abs(x) > 1).any())
        with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(SR); h.writeframes((np.clip(x, -1, 1)*32767).astype('<i2').tobytes())
        I.append(dict(id=i, mode='sound', path=str(f), sha=hashlib.sha256(f.read_bytes()).hexdigest(), q=q, seconds=len(x)/SR, **k))
    sex = {r['ActorID']: r['Sex'] for r in csv.DictReader((AUDIO/'cremad/VideoDemographics.csv').open())}; actors = sorted(sum((rng.sample(sorted(a for a in sex if sex[a] == g), 5) for g in ('Female', 'Male')), [])); code = lambda a, s, e: f"{a}_{s}_{e}_{'HI' if s == 'IEO' and e != 'NEU' else 'XX'}"
    with cf.ThreadPoolExecutor(8) as ex: list(ex.map(fetch, [code(a, s, e) for a in actors for s in SAY for e in TONE]))
    voice = {(a, s, e): level(librosa.load(AUDIO/'cremad'/(code(a, s, e)+'.wav'), sr=SR)[0]) for a in actors for s in SAY for e in TONE}
    for (a, s, e), x in voice.items(): put(f'voice_{a}_{s}_{e}', x, kind='voice', actor=a, sentence=s, thing=e, valence=dict(HAP=1, NEU=0).get(e, -1))
    cells = [(a, s) for s in SAY for a in actors]; k = 0
    for t, (n, v) in EVENT.items():
        for c, src in enumerate(rng.sample(sorted(by[t]), 5)):
            x = level(excerpt(librosa.load(io.BytesIO(by[t][src]['audio']['bytes']), sr=SR)[0])); meta = dict(thing=t, valence=v, source=src, esc=by[t][src]['filename']); put(f'event_{t}_{src}', x, kind='event', **meta)
            if v and c < 3: a, s = cells[k % len(cells)]; k += 7; y = voice[a, s, 'NEU']; n_ = max(len(x), len(y)); put(f'both_{t}_{src}', np.pad(x, (0, n_-len(x)))+np.pad(y, (0, n_-len(y))), kind='both', actor=a, sentence=s, **meta)
        I.append(dict(id=f'text_event_{t}', mode='text', name=n, q=q, kind='event', thing=t, valence=v))
    for s, w in SAY.items():
        for e, n in TONE.items(): I.append(dict(id=f'text_voice_{s}_{e}', mode='text', name=f'a person saying "{w}" in a {n} voice', q=q, kind='voice', sentence=s, thing=e, valence=dict(HAP=1, NEU=0).get(e, -1)))
    I.append(dict(id='mute', mode='mute', q=q, kind='mute'))
    out.write_text(json.dumps(dict(seed=SEED, cremad=REV, inputs=I, questions=Q), indent=0)+'\n'); print(len(I), 'inputs', len(Q), 'questions', sum(len(x['q']) for x in I), 'answers', clipped, 'clipped', actors, {t: len(v) for t, v in by.items()}, collections.Counter((x['mode'], x['kind']) for x in I))
