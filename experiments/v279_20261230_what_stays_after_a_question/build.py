"""v279 material. Run on RLG00. Each clip holds three unrelated facts: the sentence, the voice (man or woman) and the animal in the background."""
import hashlib, json, random, wave
from pathlib import Path
import librosa, numpy as np
HERE = Path(__file__).resolve().parent; OUT = Path('/mnt/local/i_Angus/lalm_reasoning/v279'); OUT.mkdir(exist_ok=True); SEED = 2791230; SNR = 5
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sex = json.loads((HERE/'speakers.json').read_text()); rng = random.Random(SEED)
speech = json.loads((next(HERE.parent.glob('v248_*'))/'manifest.json').read_text())['items']; root = next(HERE.parent.glob('v248_*'))/'audio'
bank = json.loads((next(HERE.parent.glob('v081_*'))/'manifest.json').read_text(encoding='utf-8')); NAME = dict(dog='dog', pig='pig', cow='cow', frog='frog', cat='cat', sheep='sheep', chirping_birds='bird')
pool = {a: sorted([r for r in bank if r['category'] == a], key=lambda r: r['id']) for a in NAME}
for a in pool: rng.shuffle(pool[a])
items, man = [], [a for a in NAME]
by = {}
for s in speech: by.setdefault(s['speaker'], []).append(s)
order = {g: 0 for g in 'MF'}
for sp in sorted(by):
    for k, s in enumerate(by[sp]):
        g = sex[sp]; a = man[order[g] % 7]; order[g] += 1; r = pool[a].pop(); w = s['bank']['0']['wav'][0]; assert sha(root/w['file']) == w['sha'] and sha(r['paths']['sound']) == r['sha']['sound']
        x, _ = librosa.load(root/w['file'], sr=16000); b, _ = librosa.load(r['paths']['sound'], sr=16000); x = np.trim_zeros(x); n = max(80000, len(x)+16000); y = np.zeros(n); y[8000:8000+len(x)] = x
        b = np.resize(b, n); act = np.sqrt((x**2).mean()); loud = np.sqrt(np.sort(b**2)[-len(b)//4:].mean()); y = y+b*act/loud*10**(-SNR/20); y = y/max(1, np.abs(y).max()/.95)
        f = OUT/f"{sp}_{k}_{a}.wav"
        with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(16000); h.writeframes((y*32767).astype('<i2').tobytes())
        other = rng.choice([t for t in by[sp] if t is not s])['transcript'].lower(); wrong = rng.choice([q for q in NAME if q != a])
        items.append(dict(id=f.stem, speaker=sp, path=str(f), sha=sha(f), seconds=round(n/16000, 2), background=r['id'],
            words=[s['transcript'].lower(), other], voice=['man', 'woman'] if g == 'M' else ['woman', 'man'], animal=[NAME[a], NAME[wrong]]))    # correct option first
p = HERE/'manifest.json'; assert not p.exists(); p.write_text(json.dumps(dict(seed=SEED, snr=SNR, items=items), indent=0)+'\n')
print(len(items), 'clips', order, 'seconds', min(i['seconds'] for i in items), max(i['seconds'] for i in items))
