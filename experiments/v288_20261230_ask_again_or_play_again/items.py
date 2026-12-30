"""Run once on RLG00 after the words of extract.py are in place. Adds eight ESC-50 classes not used before and the typed words. Usage: items.py PARQUET_FOLDER"""
import collections, hashlib, json, random, sys
from pathlib import Path
import pyarrow.parquet as pq
from run import HERE, NAME, SEED, TMP
out = HERE/'items.json'; assert not out.exists(), 'items are frozen'; rng = random.Random(SEED); by = collections.defaultdict(dict); speech = json.loads((TMP/'speech.json').read_text()); assert all(hashlib.sha256((TMP/x['file']).read_bytes()).hexdigest() == x['sha'] for x in speech)
for p in sorted(Path(sys.argv[1]).glob('*.parquet')):
    for batch in pq.ParquetFile(p).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if r['category'] in NAME['sound']: k = str(r['src_file']); c = by[r['category']]; c[k] = min(c.get(k, r), r, key=lambda v: v['filename'])
print({t: len(v) for t, v in by.items()}); I = [dict(x, use='level' if i % 20 < 4 else 'test') for i, x in enumerate(speech)]
for t in NAME['sound']:
    for i, s in enumerate(rng.sample(sorted(by[t]), min(14, len(by[t])))): b = by[t][s]['audio']['bytes']; f = TMP/f'esc_{t}_{s}.wav'; f.write_bytes(b); I.append(dict(material='sound', thing=t, source=s, file=f.name, esc=by[t][s]['filename'], sha=hashlib.sha256(b).hexdigest(), use='level' if i < 4 else 'test'))
for t in NAME['typed']: I += [dict(material='typed', thing=t, use='level' if i < 4 else 'test') for i in range(14)]
for n, x in enumerate(I): x['n'] = n
out.write_text(json.dumps(I, indent=0)+'\n'); print(len(I), collections.Counter((x['material'], x['use']) for x in I), collections.Counter((x['thing']) for x in I if x['material'] == 'sound' and x['use'] == 'test'))
