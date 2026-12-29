"""Written before any v274 score was read. Tests H1-H5 of README.md, plus hearing-versus-using (suggested by v189 checks)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import nnls, minimize_scalar
sys.stdout.reconfigure(encoding='utf-8')
H = Path(__file__).resolve().parent
M = json.loads((H/'manifest.json').read_text(encoding='utf-8')); I, Q = M['inputs'], M['questions']
raw = {x['id']: json.loads((H/'omni'/f"{x['id']}.json").read_text()) for x in I}
Z = {k: np.array(v['z'])[:, 0]-np.array(v['z'])[:, 1] for k, v in raw.items()}
lab = json.loads((H/'omni'/'runtime0.json').read_text())['labels']
kind, prop, word = (np.array([q[k] for q in Q]) for k in ('kind', 'prop', 'wording'))
AN = list(M['truth']); sg = {a: np.array([0 if t is None else 1 if t else -1 for t in M['truth'][a]]) for a in AN}
fact, isa, heard = kind == 'fact', kind == 'isa', kind == 'heard'
S = [x for x in I if x['mode'] == 'sound']; an = np.array([AN.index(x['animal']) for x in S]); X = np.stack([Z[x['id']] for x in S])
ZT = np.stack([Z[f'text_{a}'] for a in AN]); SG = np.stack([sg[a] for a in AN]); out = {}
rng = np.random.default_rng(274)

def cen(v, a=an):
    v = np.array(v, float)
    for k in set(a): v[a == k] -= v[a == k].mean(0)
    return v
r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
def gain(E, D, c): return (E[:, c]*D[:, c]).sum(1)/(D[:, c]**2).sum(1)

print('Yes/No is the top token in', round(np.mean([t in lab for v in raw.values() for t in v['top']]), 4), 'of cells; worst batch-vs-native gap', max(p for v in raw.values() for p in v['parity']))
print('\nACCURACY on facts by wording (0,1 plain; 2 = "is it false")')
for m in ('text', 'tts', 'sound'):
    xs = [x for x in I if x['mode'] == m]
    print(f'  {m:6s}', [round(np.mean([(Z[x["id"]]*sg[x["animal"]] > 0)[fact & (word == w)].mean() for x in xs]), 3) for w in range(3)],
          'is-a', round(np.mean([(Z[x["id"]]*sg[x["animal"]] > 0)[isa].mean() for x in xs]), 3))
top1 = np.mean([np.argmax([X[i][isa & (prop == e)].mean() for e in range(7)]) == an[i] for i in range(len(S))]); print('  sound: right animal has the highest is-a score:', round(top1, 3))

for bname in ('mute', 'noise', 'generic'):
    z0 = Z[bname]; D = (ZT-z0)[an]; E = X-z0; o = out[bname] = {}
    print(f'\n===== baseline: {bname}')
    res = {k: [] for k in ('g', 'use', 'neg', 'wrong', 'right')}
    R = X.copy()
    for k in range(7): R[an == k] -= R[an == k].mean(0)
    sse = {}; tot = {}
    for f in (0, 1):
        cal = fact & (word < 2) & (prop % 2 == f); te = fact & (word < 2) & (prop % 2 != f); ne = fact & (word == 2) & (prop % 2 != f)
        g = gain(E, D, cal); res['g'].append(g); res['use'].append(gain(E, D, te)); res['neg'].append(gain(E, D, ne))
        allte = fact & (prop % 2 != f); toward = D*SG[an]
        for nm, s in (('wrong', toward < 0), ('right', toward > 0)):
            c = s & allte; res[nm].append(np.array([(X[i]*SG[an[i]])[c[i]].mean() for i in range(len(S))]))
        # rivals: predict within-animal residuals on held-out facts
        own = np.stack([[X[i][isa & (prop == e)].mean() for e in range(7)] for i in range(len(S))])
        mix = lambda T: (lambda p: p/p.sum(1, keepdims=True))(np.exp((own-own.max(1, keepdims=True))/T))@ZT
        fit = minimize_scalar(lambda t: ((cen(X)[:, cal]-cen(mix(np.exp(t)))[:, cal])**2).sum(), bounds=(-3, 4), method='bounded')
        W = np.stack([nnls((ZT-z0)[:, cal].T, E[i, cal])[0] for i in range(len(S))])
        load = np.stack([(lambda k: np.linalg.svd(np.vstack([R[k][:, cal | te | ne]]), full_matrices=False)[2][0])((an == an[i]) & (np.arange(len(S)) != i)) for i in range(len(S))])
        L = np.zeros_like(X); L[:, cal | te | ne] = load; sc = (R[:, cal]*L[:, cal]).sum(1)/(L[:, cal]**2).sum(1)
        preds = {'one number (gain)': cen(g)[:, None]*D, 'mixture from recognition': cen(mix(np.exp(fit.x))), 'mixture fitted, 7 weights': cen(W@(ZT-z0)), 'free rank-1 (other clips)': sc[:, None]*L}
        for nm, c in (('facts', te), ('negated', ne), ('heard', heard)):
            tot[nm] = tot.get(nm, 0)+(R[:, c]**2).sum()
            for p, v in preds.items(): sse[nm, p] = sse.get((nm, p), 0)+((R-v)[:, c]**2).sum()
        if f == 0: print('  cells the typed name pushes the wrong way:', int(sum((toward[np.flatnonzero(an == k)[0]] < 0)[fact].sum() for k in range(7))), 'of', 7*fact.sum())
    G = {k: np.mean(v, 0) for k, v in res.items()}
    def boot(k):
        v = []
        for _ in range(2000):
            i = np.concatenate([rng.choice(np.flatnonzero(an == a), (an == a).sum()) for a in range(7)]); f = rng.integers(2)
            v.append(np.mean([r(cen(res['g'][f][i], an[i]), cen(res[k][f][i], an[i])) for f in (0, 1)]))
        return [round(float(np.percentile(v, q)), 3) for q in (2.5, 97.5)]
    print(f"  gain: mean {G['g'].mean():.3f}, within-animal sd {cen(G['g']).std():.3f}, range {G['g'].min():.2f}..{G['g'].max():.2f}; per animal {[round(G['g'][an==k].mean(),2) for k in range(7)]}")
    for k, d in (('use', 'H1 gain on unseen facts'), ('neg', 'H1 gain on unseen facts, negated wording'), ('wrong', 'H2 correct margin where the name pushes wrong'), ('right', 'H2 correct margin where the name pushes right')):
        v = np.mean([r(cen(res['g'][f]), cen(res[k][f])) for f in (0, 1)]); b = boot(k); o[k] = [float(v), b]; print(f'  {d}: within-animal r {v:+.3f} {b}')
    print('  H3 held-out within-animal R2:')
    for nm in ('facts', 'negated', 'heard'): print(f'    {nm:8s}', {p: round(1-sse[nm, p]/tot[nm], 3) for p in preds})
    o['r2'] = {f'{a}|{b}': float(1-v/tot[a]) for (a, b), v in sse.items()}
    c = fact & (word < 2); A = np.stack([np.ones(len(S)*c.sum()), np.tile(z0[c], len(S)), ZT[an][:, c].ravel()], 1); y = X[:, c].ravel(); w = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f'  H4 z = a + b*base + c*typed: a {w[0]:+.3f} b {w[1]:.3f} c {w[2]:.3f} b+c {w[1]+w[2]:.3f} R2 {1-((y-A@w)**2).mean()/y.var():.3f}')
    hear = gain(E, D, isa); use = gain(E, D, c); o['hear_use'] = [float(hear.mean()), float(use.mean()), r(cen(hear), cen(use))]
    print(f'  HEARING gain {hear.mean():.3f} (sd {cen(hear).std():.3f}) vs USING gain {use.mean():.3f} (sd {cen(use).std():.3f}); within-animal r {r(cen(hear), cen(use)):+.3f}')
    tt = [x for x in I if x['mode'] == 'tts']; Et = np.stack([Z[x['id']] for x in tt])-z0; Dt = np.stack([ZT[AN.index(x['animal'])] for x in tt])-z0
    print(f'  spoken name: hearing {gain(Et, Dt, isa).mean():.3f}, using {gain(Et, Dt, c).mean():.3f}')
Rf = cen(X)[:, fact]; s = np.linalg.svd(Rf, compute_uv=False)**2
nul = np.mean([(lambda t: t[0]/t.sum())(np.linalg.svd(np.stack([rng.permutation(Rf[:, j]) for j in range(Rf.shape[1])], 1), compute_uv=False)**2) for _ in range(30)])
per = [(lambda t: t[0]/t.sum())(np.linalg.svd(Rf[an == k], compute_uv=False)**2) for k in range(7)]
print('\nfirst component of within-animal residuals: pooled', round(s[0]/s.sum(), 3), 'shuffled', round(nul, 3), 'per animal', np.round(per, 2))
a, b = cen(X)[:, fact & (word == 0)], cen(X)[:, fact & (word == 1)]; print('paraphrase agreement of residuals (noise ceiling guide): r', round(r(a.ravel(), b.ravel()), 3))
(H/'summary.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
