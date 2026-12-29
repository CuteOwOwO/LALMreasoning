"""Written before any v277 score was read. Criteria S1-S4 are in README.md."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; rng = np.random.default_rng(277)
M = json.loads((next(H.parent.glob('v274_*'))/'manifest.json').read_text(encoding='utf-8')); keep = [i for i, q in enumerate(M['questions']) if q['kind'] != 'heard']; Q = [M['questions'][i] for i in keep]; AN = list(M['truth'])
R = {p.stem: json.loads(p.read_text()) for p in (H/'omni').glob('*.json') if not p.name.startswith('runtime')}
Z = {k: np.array(v['z'])[:, 0]-np.array(v['z'])[:, 1] for k, v in R.items()}
kind, prop, word = (np.array([q[k] for q in Q]) for k in ('kind', 'prop', 'wording')); fact = kind == 'fact'; plain, neg = fact & (word < 2), fact & (word == 2)
SG = {a: np.array([1 if M['truth'][a][i] else -1 for i in keep]) for a in AN}; z0 = Z['mute']; full = {a: Z[f'text_{a}_something_1'] for a in AN}
gain = lambda z, a, c=plain: float((z-z0)[c]@(full[a]-z0)[c]/((full[a]-z0)[c]@(full[a]-z0)[c])); acc = lambda z, a, c: float((z*SG[a] > 0)[c].mean()); out = {}
def width(ks, g):
    """Share of the path between the last point below 20% and the first point after it that stays above 80%, each interpolated."""
    ks, g = np.array(ks, float), np.array(g, float); span = g[-1]-g[0]
    if span < .2: return np.nan
    u = (g-g[0])/span; f = np.linspace(0, 1, 2001); y = np.interp(f, ks, u); lo = f[np.flatnonzero(y <= .2)[-1]]; hi = f[np.flatnonzero(y >= .8)[0]]
    hi = f[[i for i in np.flatnonzero(y >= .8) if f[i] >= lo][0]] if any(f[np.flatnonzero(y >= .8)] >= lo) else hi; return max(float(hi-lo), 0.)
curves = {}
for a in AN:
    for n in ('something', 'object'): curves['word', n, a, n] = sorted((v['k'], gain(Z[k], a)) for k, v in R.items() if v['arm'] == 'text' and v['animal'] == a and v['neutral'] == n)
for arm in ('sound', 'tts'):
    for c in sorted({v['clip'] for v in R.values() if v['arm'] == arm}):
        rows = sorted((v['k'], gain(Z[k], v['animal'])) for k, v in R.items() if v['arm'] == arm and v['clip'] == c); a = next(v['animal'] for v in R.values() if v.get('clip') == c); curves[arm, arm, a, c] = rows
W = {k: width(*zip(*v)) for k, v in curves.items()}
print('S1/S3 transition width (share of the path from 20% to 80%)')
per = {}
for g in ('something', 'object', 'sound', 'tts'):
    w = {a: np.nanmean([v for k, v in W.items() if k[1] == g and k[2] == a] or [np.nan]) for a in AN}; per[g] = np.array([w[a] for a in AN]); al = [v for k, v in W.items() if k[1] == g]
    print(f'  {g:9s} mean {np.nanmean(al):.3f}  range {np.nanmin(al):.3f}..{np.nanmax(al):.3f}  usable {np.isfinite(al).sum()}/{len(al)}'); out[f'width|{g}'] = float(np.nanmean(al))
for g in ('something', 'object', 'tts'):
    d = per['sound']-per[g]; b = [np.nanmean(d[rng.integers(7, size=7)]) for _ in range(5000)]; print(f'  sound minus {g}: {np.nanmean(d):+.3f} [{np.nanpercentile(b,2.5):+.3f}, {np.nanpercentile(b,97.5):+.3f}] ratio {np.nanmean(per[g])/np.nanmean(per["sound"]):.2f}')
print('  mean curves'); 
for g in ('something', 'object', 'sound', 'tts'):
    v = [np.array(c) for k, c in curves.items() if k[1] == g]; print(f'   {g:9s}', ' '.join(f'{k:g}:{m:.2f}' for k, m in zip(v[0][:, 0], np.mean([x[:, 1] for x in v], 0))))
mid = lambda v: float(np.mean([.3 < x < .9 for x in v]))
print('  largest single jump per curve, per 0.1 of path:', {g: round(float(np.mean([max(abs(b[1]-a[1])/((b[0]-a[0])/.1) for a, b in zip(c, c[1:])) for k, c in curves.items() if k[1] == g])), 3) for g in ('something', 'object', 'sound', 'tts')})
print('\nS2 m of 8 slots name the animal: gain | plain | negated')
for m in (0, 1, 2, 4, 8): z = [(Z[f'slots_{a}_{m}'], a) for a in AN]; row = [np.mean([gain(*t) for t in z]), np.mean([acc(*t, plain) for t in z]), np.mean([acc(*t, neg) for t in z])]; out[f'slots|{m}'] = row; print(f'  m={m}: {row[0]:.3f} | {row[1]:.3f} | {row[2]:.3f}   per animal {[round(gain(*t), 2) for t in z]}')
print('\nS4 natural inputs')
G = []
for i in range(10):
    z = [(Z[f'natural_{a}_{i}'], a) for a in AN]; g = [gain(*t) for t in z]; G += g; print(f'  "{R[f"natural_dog_{i}"]["say"]}": gain {np.mean(g):.2f} ({min(g):.2f}..{max(g):.2f}) plain {np.mean([acc(*t, plain) for t in z]):.3f} negated {np.mean([acc(*t, neg) for t in z]):.3f}')
N = {}
for s in ('clean', 10, 0, -10, -20):
    z = [(Z[k], v['animal']) for k, v in R.items() if (v['arm'] == 'snr' and v['k'] == s) or (s == 'clean' and v['arm'] == 'sound' and v['k'] == 1)]; g = [gain(*t) for t in z]; N[s] = g; print(f'  recording, {s} dB: gain {np.mean(g):.2f} ({min(g):.2f}..{max(g):.2f}) plain {np.mean([acc(*t, plain) for t in z]):.3f} negated {np.mean([acc(*t, neg) for t in z]):.3f}')
allN = sum(N.values(), []); hed = G[4*7:]; print(f'  share in between (.3 to .9): typed variants {mid(G):.3f} (typos/short {mid(G[:28]):.3f}, hedged {mid(hed):.3f}); recordings over all noise levels {mid(allN):.3f}, clean {mid(N["clean"]):.3f}')
out['S4'] = dict(typed=mid(G), typos=mid(G[:28]), hedged=mid(hed), noisy=mid(allN), clean=mid(N['clean']))
print('\nDoes one curve link gain to accuracy across all input kinds? corr(gain, plain), corr(gain, negated):')
for g, f in (('words', lambda v: v['arm'] == 'text'), ('recordings', lambda v: v['arm'] in ('sound', 'snr')), ('spoken', lambda v: v['arm'] == 'tts'), ('natural text', lambda v: v['arm'] == 'natural')):
    z = [(Z[k], v['animal']) for k, v in R.items() if f(v)]; g0 = [gain(*t) for t in z]; print(f'  {g:13s} {np.corrcoef(g0, [acc(*t, plain) for t in z])[0,1]:+.2f} {np.corrcoef(g0, [acc(*t, neg) for t in z])[0,1]:+.2f}')
(H/'summary.json').write_text(json.dumps(out, indent=1, default=float)+'\n', encoding='utf-8', newline='\n')
