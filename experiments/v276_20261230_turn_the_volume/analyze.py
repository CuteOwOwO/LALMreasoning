"""Written before any v276 score was read. Criteria C1-C3 are in README.md."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; rng = np.random.default_rng(276)
M = json.loads((next(H.parent.glob('v274_*'))/'manifest.json').read_text(encoding='utf-8')); Q = M['questions']; AN = list(M['truth'])
R = {p.stem: json.loads(p.read_text()) for p in (H/'omni').glob('*.json') if not p.name.startswith('runtime')}
Z = {k: np.array(v['z'])[:, 0]-np.array(v['z'])[:, 1] for k, v in R.items()}
kind, prop, word = (np.array([q[k] for q in Q]) for k in ('kind', 'prop', 'wording')); fact, isa = kind == 'fact', kind == 'isa'
SG = {a: np.array([0 if t is None else 1 if t else -1 for t in M['truth'][a]]) for a in AN}; z0 = Z['mute']; full = {a: Z[f'text_{a}_something_1'] for a in AN}
gain = lambda z, a, c: float((z-z0)[c]@(full[a]-z0)[c]/((full[a]-z0)[c]@(full[a]-z0)[c]))
acc = lambda z, a, c: float((z*SG[a] > 0)[c].mean()); plain, neg = fact & (word < 2), fact & (word == 2); out = {}
print('inputs', len(R)); print('alpha=1 identical for both neutral words:', max(np.abs(Z[f'text_{a}_something_1']-Z[f'text_{a}_object_1']).max() for a in AN))
old = {a: np.array(json.loads((next(H.parent.glob('v274_*'))/'omni'/f'text_{a}.json').read_text())['z']) for a in AN}
print('alpha=1 vs v274 typed name, max gap:', round(max(np.abs(old[a][:, 0]-old[a][:, 1]-full[a]).max() for a in AN), 3))
print('\nC1 turn the WORD down (mean over 7 animals)')
for n in ('something', 'object'):
    for k in (1, .75, .5, .35, .25, .15, 0):
        zs = [(Z[f'text_{a}_{n}_{k}'], a) for a in AN]; row = [np.mean([f(z, a, c) for z, a in zs]) for f, c in ((gain, plain), (acc, plain), (acc, neg), (acc, isa))]; out[f'text|{n}|{k}'] = row
        print(f'  {n:9s} alpha {k:<4}: gain {row[0]:.3f} | plain {row[1]:.3f} | negated {row[2]:.3f} | is-a {row[3]:.3f}')
clips = sorted({v['clip'] for v in R.values() if 'clip' in v}); an = {v['clip']: v['animal'] for v in R.values() if 'clip' in v}
print(f'\nC2 turn the SOUND up ({len(clips)} recordings)')
for arm, ks in (('scale', (.5, 1, 1.5, 2, 3)), ('random', (1.5, 2, 3))):
    for k in ks:
        row = [np.mean([f(Z[f'{c}_{arm}_{k}'], an[c], q) for c in clips]) for f, q in ((gain, plain), (acc, plain), (acc, neg), (acc, isa))]; out[f'{arm}|{k}'] = row
        print(f'  {arm:6s} x{k:<3}: gain {row[0]:.3f} | plain {row[1]:.3f} | negated {row[2]:.3f} | is-a {row[3]:.3f}')
def boot(d):                                            # recordings resampled within animal
    d = np.array(d); a = np.array([AN.index(an[c]) for c in clips]); v = [np.mean(np.concatenate([rng.choice(d[a == k], (a == k).sum()) for k in range(7)])) for _ in range(4000)]
    return round(float(d.mean()), 4), [round(float(np.percentile(v, q)), 4) for q in (2.5, 97.5)]
print('  beta picked per recording on half the facts, scored on the other half, change from the original recording:')
for nm, c in (('plain', plain), ('negated', neg)):
    d, dr, g = [], [], []
    for x in clips:
        t, u, w = [], [], []
        for f in (0, 1):
            cal, te = plain & (prop % 2 == f), c & (prop % 2 != f); b = max((1.5, 2, 3), key=lambda k: gain(Z[f'{x}_scale_{k}'], an[x], cal))
            t.append(acc(Z[f'{x}_scale_{b}'], an[x], te)-acc(Z[f'{x}_scale_1'], an[x], te)); u.append(acc(Z[f'{x}_random_{b}'], an[x], te)-acc(Z[f'{x}_scale_1'], an[x], te)); w.append(gain(Z[f'{x}_scale_{b}'], an[x], plain & (prop % 2 != f))-gain(Z[f'{x}_scale_1'], an[x], plain & (prop % 2 != f)))
        d.append(np.mean(t)); dr.append(np.mean(u)); g.append(np.mean(w))
    out[f'C2|{nm}'] = [boot(d), boot(dr), boot(g)]; print(f'    {nm:8s}: louder sound {boot(d)} | same-size random change {boot(dr)} | gain change {boot(g)}')
print('\nC3 does a quiet WORD make the same item-level answers as the SOUND? RMSE on held-out facts, all three wordings')
K = [(n, k) for n in ('something', 'object') for k in (1, .75, .5, .35, .25, .15, 0)]; e = {k: [] for k in ('quiet word', 'full word', 'full word x gain (straight line)', 'silence', 'quiet word of a wrong animal')}
for x in clips:
    z, a = Z[f'{x}_scale_1'], an[x]; t = {k: [] for k in e}
    for f in (0, 1):
        cal, te = plain & (prop % 2 == f), fact & (prop % 2 != f); g = gain(z, a, cal); n, k = min(K, key=lambda q: abs(gain(Z[f'text_{a}_{q[0]}_{q[1]}'], a, cal)-g)); rm = lambda p: np.sqrt(((p-z)[te]**2).mean())
        t['quiet word'].append(rm(Z[f'text_{a}_{n}_{k}'])); t['full word'].append(rm(full[a])); t['full word x gain (straight line)'].append(rm(z0+g*(full[a]-z0))); t['silence'].append(rm(z0)); t['quiet word of a wrong animal'].append(np.mean([rm(Z[f'text_{b}_{n}_{k}']) for b in AN if b != a]))
    for k in e: e[k].append(np.mean(t[k]))
for k in e: print(f'  {k:34s} {np.mean(e[k]):.3f}', '' if k == 'quiet word' else f'| minus quiet word {boot(np.array(e[k])-np.array(e["quiet word"]))}'); out[f'C3|{k}'] = float(np.mean(e[k]))
(H/'summary.json').write_text(json.dumps(out, indent=1, default=float)+'\n', encoding='utf-8', newline='\n')
