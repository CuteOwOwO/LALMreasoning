"""Run on RLG99, where the LibriSpeech archive is. Takes 4 short sentences from each test-other speaker (none of them in v248/v279)."""
import hashlib, io, json, random, re, sys, tarfile, wave
from pathlib import Path
import soundfile
HERE = Path(__file__).resolve().parent; A = Path(sys.argv[1]); (HERE/'audio').mkdir(exist_ok=True); rng = random.Random(2801230)
old = {i['speaker'] for i in json.loads((next(HERE.parent.glob('v248_*'))/'manifest.json').read_text())['items']}
sex, text, flac = {}, {}, {}
with tarfile.open(A, 'r:gz') as t:
    for m in t:
        if m.name.endswith('SPEAKERS.TXT'):
            for l in t.extractfile(m).read().decode('utf8', 'replace').splitlines():
                if not l.startswith(';'): v = [c.strip() for c in l.split('|')]; sex[v[0]] = v[1]
        elif m.name.endswith('.trans.txt'):
            for l in t.extractfile(m).read().decode().splitlines(): k, s = l.split(' ', 1); text[k] = s.lower()
        elif m.name.endswith('.flac') and m.size < 110000: flac[Path(m.name).stem] = t.extractfile(m).read()
use = {}
for k, raw in sorted(flac.items()):
    n = soundfile.info(io.BytesIO(raw)).frames; w = text[k].split()
    if 24000 <= n <= 72000 and 4 <= len(w) <= 16: use.setdefault(k.split('-')[0], []).append(k)
long = lambda s: {w for w in re.findall(r"[a-z]+", s) if len(w) >= 5}
def choose(ks):
    """Four sentences; in each pair both sentences own a word of five or more letters that the other lacks."""
    for _ in range(500):
        p = rng.sample(ks, 4)
        if all(long(text[p[i]])-set(text[p[i ^ 1]].split()) for i in range(4)): return p
picked = {s: choose(ks) for s, ks in sorted(use.items()) if len(ks) >= 4 and s not in old and s in sex}; picked = {s: p for s, p in picked.items() if p}
n = min(16, *[sum(sex[s] == g for s in picked) for g in 'MF']); keep = sorted(sum([rng.sample([s for s in picked if sex[s] == g], n) for g in 'MF'], [])); out = []
for s in keep:
    p = picked[s]
    for i, k in enumerate(p):
        y, sr = soundfile.read(io.BytesIO(flac[k]), dtype='int16'); assert sr == 16000 and y.ndim == 1; f = HERE/'audio'/f'{k}.wav'
        with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(16000); h.writeframes(y.astype('<i2').tobytes())
        o = p[i ^ 1]; w = max(sorted(long(text[k])-set(text[o].split())), key=len); out.append(dict(utt=k, speaker=s, sex=sex[s], pair=f'{s}_{i//2}', sentence=text[k], other=text[o], word=w, sha=hashlib.sha256(f.read_bytes()).hexdigest()))
for x in out: x['other_word'] = next(y['word'] for y in out if y['pair'] == x['pair'] and y is not x)
(HERE/'speech.json').write_text(json.dumps(dict(archive=A.name, archive_sha=hashlib.sha256(A.read_bytes()).hexdigest(), items=out), indent=0)+'\n'); print(len(out), 'sentences', len(keep), 'speakers', n, 'per sex'); print(out[0], out[1])
