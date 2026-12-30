"""Run on RLG00 after extract.py. Adds an unused animal recording behind each sentence, as in v279."""
import hashlib, json, random, wave
from pathlib import Path
import librosa, numpy as np
HERE = Path(__file__).resolve().parent; OUT = Path('/mnt/local/i_Angus/lalm_reasoning/v280'); OUT.mkdir(exist_ok=True); SEED, SNR = 2801230, 5
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); rng = random.Random(SEED); NAME = dict(dog='dog', pig='pig', cow='cow', frog='frog', cat='cat', sheep='sheep', chirping_birds='bird')
used = {i['background'] for i in json.loads((next(HERE.parent.glob('v279_*'))/'manifest.json').read_text())['items']}; bank = json.loads((next(HERE.parent.glob('v081_*'))/'manifest.json').read_text(encoding='utf-8'))
pool = {a: sorted([r for r in bank if r['category'] == a and r['id'] not in used], key=lambda r: r['id']) for a in NAME}; [rng.shuffle(v) for v in pool.values()]; items, count = [], dict(M=0, F=0)
for s in json.loads((HERE/'speech.json').read_text())['items']:
    a = list(NAME)[count[s['sex']] % 7]; count[s['sex']] += 1; r = pool[a].pop(); w = HERE/'audio'/f"{s['utt']}.wav"; assert sha(w) == s['sha'] and sha(r['paths']['sound']) == r['sha']['sound']
    x, _ = librosa.load(w, sr=16000); b, _ = librosa.load(r['paths']['sound'], sr=16000); n = max(80000, len(x)+16000); y = np.zeros(n); y[8000:8000+len(x)] = x; b = np.resize(b, n)
    y = y+b*np.sqrt((x**2).mean())/np.sqrt(np.sort(b**2)[-n//4:].mean())*10**(-SNR/20); y = y/max(1, np.abs(y).max()/.95); f = OUT/f"{s['utt']}_{a}.wav"
    with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(16000); h.writeframes((y*32767).astype('<i2').tobytes())
    m = 'man' if s['sex'] == 'M' else 'woman'; items.append(dict(id=f.stem, speaker=s['speaker'], pair=s['pair'], path=str(f), sha=sha(f), background=r['id'], man=s['sex'] == 'M', voice=[m, 'woman' if m == 'man' else 'man'], sentence=[s['sentence'], s['other']], word=[s['word'], s['other_word']],
        typed=f'a {m} says "{s["sentence"]}" while a {NAME[a]} is heard in the background.'))
p = HERE/'manifest.json'; assert not p.exists(); p.write_text(json.dumps(dict(seed=SEED, snr=SNR, items=items), indent=0)+'\n'); print(len(items), 'clips', count, items[0])
