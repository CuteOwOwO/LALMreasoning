"""Post hoc: does adding noise to a recording raise accuracy on the negated wording? Balanced over Yes and No cells, per animal."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; rng = np.random.default_rng(1)
M = json.loads((next(H.parent.glob('v274_*'))/'manifest.json').read_text(encoding='utf-8')); keep = [i for i, q in enumerate(M['questions']) if q['kind'] != 'heard']; Q = [M['questions'][i] for i in keep]; AN = list(M['truth'])
R = {p.stem: json.loads(p.read_text()) for p in (H/'omni').glob('*.json') if not p.name.startswith('runtime')}; Z = {k: np.array(v['z'])[:, 0]-np.array(v['z'])[:, 1] for k, v in R.items()}
kind, word, prop = (np.array([q[k] for q in Q]) for k in ('kind', 'wording', 'prop')); fact = kind == 'fact'
T = {a: np.array([M['truth'][a][i] for i in keep], object) for a in AN}
def bal(z, a, c):
    t = T[a]; return np.mean([((z > 0) == v)[c & (t == v)].mean() for v in (True, False)])
clips = sorted({v['clip'] for v in R.values() if v['arm'] == 'sound'}); lev = [-20, -10, 0, 10, 'clean']
name = lambda c, s: f'{c}_scale_1.0' if s == 'clean' else f'{c}_snr_{s}'
for w, n in ((fact & (word < 2), 'plain'), (fact & (word == 2), 'negated')):
    A = np.array([[bal(Z[name(c, s)], R[name(c, s)]['animal'], w) for s in lev] for c in clips]); an = np.array([R[name(c, 'clean')]['animal'] for c in clips]); P = np.array([A[an == a].mean(0) for a in AN]); d = P[:, 0]-P[:, -1]; b = d[rng.integers(7, size=(5000, 7))].mean(1)
    print(n, 'balanced accuracy by SNR', dict(zip(map(str, lev), P.mean(0).round(3))), '| -20 dB minus clean', round(d.mean(), 3), np.percentile(b, [2.5, 97.5]).round(3), 'animals up', int((d > 0).sum()), '/7 | silence', round(np.mean([bal(Z['mute'], a, w) for a in AN]), 3), '| typed', round(np.mean([bal(Z[f'text_{a}_something_1'], a, w) for a in AN]), 3))
    print('   per animal', dict(zip(AN, P.round(2).tolist())))
isa = {e: (kind == 'isa') & (prop == e) for e in range(7)}
print('recognised by SNR', {str(s): round(float(np.mean([np.argmax([Z[name(c, s)][isa[e]].mean() for e in range(7)]) == AN.index(R[name(c, s)]['animal']) for c in clips])), 2) for s in lev})
