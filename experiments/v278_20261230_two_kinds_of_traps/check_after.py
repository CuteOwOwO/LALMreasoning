"""Post hoc, after the verdict was known. (1) Does gain track accuracy, not only margin, on new negations? (2) How many of the negated cells just repeat the plain answer? (3) What balanced accuracy does silence give?"""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; rng = np.random.default_rng(5); M = json.loads((H/'manifest.json').read_text(encoding='utf-8')); I, Q = M['inputs'], M['questions']; AN = list(M['truth'])
fam, fold = (np.array([q[k] for q in Q]) for k in ('fam', 'fold')); SG = np.array([[1 if t else -1 for t in M['truth'][a]] for a in AN]); S = [x for x in I if x['mode'] == 'sound']; an = np.array([AN.index(x['animal']) for x in S])
NEW = ['neg_wrong', 'neg_fail', 'neg_mistake', 'neg_swap', 'neg_opposite']; plain = np.isin(fam, ['plain0', 'plain1'])
def bal(z, k, c): ok = z*SG[k] > 0; return float(np.mean([ok[c & (SG[k] == s)].mean() for s in (1, -1)]))
def cen(v, g):
    v = np.array(v, float)
    for k in set(g): v[g == k] -= v[g == k].mean()
    return v
for m in ('omni', 'omni7b', 'qwen2_audio', 'audio_flamingo3'):
    Z = {x['id']: (lambda z: z[:, 0]-z[:, 1])(np.array(json.loads((H/m/f"{x['id']}.json").read_text())['z'])) for x in I}; X = np.stack([Z[x['id']] for x in S]); ZT = np.stack([Z[f'text_{a}'] for a in AN]); z0 = Z['mute']; r = []; D = (ZT-z0)[an]
    G = [((X-z0)[:, plain & (fold == f)]*D[:, plain & (fold == f)]).sum(1)/(D[:, plain & (fold == f)]**2).sum(1) for f in (0, 1)]
    A = [np.array([np.mean([bal(X[i], an[i], (fam == w) & (fold == 1-f)) for w in NEW]) for i in range(len(S))]) for f in (0, 1)]
    P = [np.array([bal(X[i], an[i], plain & (fold == 1-f)) for i in range(len(S))]) for f in (0, 1)]
    f = lambda Y, i: np.mean([np.corrcoef(cen(G[k][i], an[i]), cen(Y[k][i], an[i]))[0, 1] for k in (0, 1)])
    draws = [np.concatenate([rng.choice(np.flatnonzero(an == a), 8) for a in range(7)]) for _ in range(1000)]
    show = lambda Y: f"{f(Y, np.arange(56)):+.2f} [{np.nanpercentile([f(Y, d) for d in draws], 2.5):+.2f}, {np.nanpercentile([f(Y, d) for d in draws], 97.5):+.2f}]"
    d = np.array([[np.mean([bal(X[i], k, fam == w) for i in np.flatnonzero(an == k)])-bal(ZT[k], k, fam == w) for w in NEW] for k in range(7)])
    copy = lambda z: np.mean([((z[fam == w] > 0) == (z[fam == 'plain0'] > 0)).mean() for w in NEW])
    print(f"{m:16s} gain~accuracy: new negations {show(A)}, plain {show(P)} | typed copies plain {np.mean([copy(z) for z in ZT]):.2f}, sound {np.mean([copy(z) for z in X]):.2f} | silence balanced acc, new negations {np.mean([bal(z0, k, fam == w) for k in range(7) for w in NEW]):.2f}")
    print('      sound minus text by animal', dict(zip(AN, d.mean(1).round(2).tolist())))
