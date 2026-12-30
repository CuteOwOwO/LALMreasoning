"""Run once on RLG99, where Speech Commands v0.02 is. 20 speakers per word, no speaker used twice or heard in v285. Usage: extract.py ARCHIVE OUT_FOLDER V285_ITEMS"""
import collections, hashlib, io, json, random, sys, tarfile, wave
from pathlib import Path
import numpy as np
WORDS = ['stop', 'nine', 'zero', 'three', 'left', 'right', 'yes', 'four']; out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); rng = random.Random(2881230); raw = collections.defaultdict(dict); used = {x['source'] for x in json.loads(Path(sys.argv[3]).read_text()) if x['material'] == 'speech'}
with tarfile.open(sys.argv[1], 'r:gz') as t:
    for m in t:
        p = m.name.strip('./').split('/')
        if len(p) == 2 and p[0] in WORDS and p[1].endswith('_nohash_0.wav'):
            b = t.extractfile(m).read()
            with wave.open(io.BytesIO(b)) as h: y = np.frombuffer(h.readframes(h.getnframes()), '<i2')/32768; ok = h.getframerate() == 16000 and len(y) == 16000
            if ok and np.abs(y).max() > .1: raw[p[0]][p[1].split('_')[0]] = b
items = []
for w in WORDS:
    s = sorted(set(raw[w])-used); rng.shuffle(s)
    for k in s[:20]: used.add(k); f = out/f'{w}_{k}.wav'; f.write_bytes(raw[w][k]); items.append(dict(material='speech', thing=w, source=k, file=f.name, sha=hashlib.sha256(raw[w][k]).hexdigest()))
(out/'speech.json').write_text(json.dumps(items, indent=0)+'\n'); print(len(items), 'words', {w: len(raw[w]) for w in WORDS})
