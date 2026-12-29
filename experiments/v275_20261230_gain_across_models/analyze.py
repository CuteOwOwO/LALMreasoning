"""Written before any v275 score was analysed. Usage: analyze.py MODEL. Criteria are in README.md."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; model = sys.argv[1]
M = json.loads((H/'manifest.json').read_text(encoding='utf-8')); I, Q = M['inputs'], M['questions']
raw = {x['id']: json.loads((H/model/f"{x['id']}.json").read_text()) for x in I}; lab = json.loads((H/model/'runtime.json').read_text())['labels']
Z = {k: np.array(v['z'])[:, 0]-np.array(v['z'])[:, 1] for k, v in raw.items()}
kind, prop, word = (np.array([q[k] for q in Q]) for k in ('kind', 'prop', 'wording')); fact, isa, heard = (kind == k for k in ('fact', 'isa', 'heard'))
AN = list(M['truth']); SG = np.array([[0 if t is None else 1 if t else -1 for t in M['truth'][a]] for a in AN]); rng = np.random.default_rng(275)
S = [x for x in I if x['mode'] == 'sound']; an = np.array([AN.index(x['animal']) for x in S]); X = np.stack([Z[x['id']] for x in S]); ZT = np.stack([Z[f'text_{a}'] for a in AN])
def cen(v, a=an):
    v = np.array(v, float)
    for k in set(a): v[a == k] -= v[a == k].mean(0)
    return v
r = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float('nan')
gain = lambda E, D, c: (E[:, c]*D[:, c]).sum(1)/(D[:, c]**2).sum(1)
acc = {m: [float(np.mean([(Z[x['id']]*SG[AN.index(x['animal'])] > 0)[fact & (word == w)].mean() for x in I if x['mode'] == m])) for w in range(3)] for m in ('text', 'tts', 'sound')}
valid = float(np.mean([t in lab for x in I if x['mode'] in acc for t in raw[x['id']]['top']])); gate = min(acc['text'][:2]) >= .75 and valid >= .9
o = dict(model=model, yes_no_top=valid, accuracy=acc, interpretable=gate); s = [x['animal'] for x in S]
o['negated_sound_minus_text_by_animal'] = {a: round(float(np.mean([(X[i]*SG[k] > 0)[fact & (word == 2)].mean() for i in np.flatnonzero(an == k)])-((ZT[k]*SG[k]) > 0)[fact & (word == 2)].mean()), 3) for k, a in enumerate(AN)}
o['recognised'] = float(np.mean([np.argmax([X[i][isa & (prop == e)].mean() for e in range(7)]) == an[i] for i in range(len(S))]))
for base in ('mute', 'noise', 'generic'):
    z0 = Z[base]; D = (ZT-z0)[an]; E = X-z0; R = cen(X); res = {k: [] for k in ('g', 'use', 'neg', 'wrong', 'right')}; sse, tot = {}, {}
    own = np.stack([[X[i][isa & (prop == e)].mean() for e in range(7)] for i in range(len(S))])
    def mix(t): p = np.exp((own-own.max(1, keepdims=True))/t); return (p/p.sum(1, keepdims=True))@ZT
    for f in (0, 1):
        cal, te, ne = (fact & (word < 2) & (prop % 2 == f)), (fact & (word < 2) & (prop % 2 != f)), (fact & (word == 2) & (prop % 2 != f)); g = gain(E, D, cal)
        res['g'].append(g); res['use'].append(gain(E, D, te)); res['neg'].append(gain(E, D, ne)); tw = D*SG[an]
        for nm, c in (('wrong', tw < 0), ('right', tw > 0)): res[nm].append(np.array([(X[i]*SG[an[i]])[c[i] & fact & (prop % 2 != f)].mean() for i in range(len(S))]))
        fit = minimize_scalar(lambda t: ((R-cen(mix(np.exp(t))))[:, cal]**2).sum(), bounds=(-3, 4), method='bounded')
        for nm, c in (('facts', te), ('negated', ne), ('heard', heard)):
            tot[nm] = tot.get(nm, 0)+(R[:, c]**2).sum()
            for p, v in (('gain', cen(g)[:, None]*D), ('recognition mixture', cen(mix(np.exp(fit.x))))): sse[nm, p] = sse.get((nm, p), 0)+((R-v)[:, c]**2).sum()
    b = o[base] = dict(gain_mean=float(np.mean(res['g'])), gain_sd_within=float(cen(np.mean(res['g'], 0)).std()), wrong_way_cells=int(((ZT-z0)*SG < 0)[:, fact].sum()), r2={f'{a}|{p}': round(float(1-v/tot[a]), 3) for (a, p), v in sse.items()})
    for k in ('use', 'neg', 'wrong', 'right'):
        v = [np.mean([r(cen(res['g'][f][i], an[i]), cen(res[k][f][i], an[i])) for f in (0, 1)]) for i in (np.concatenate([rng.choice(np.flatnonzero(an == a), (an == a).sum()) for a in range(7)]) for _ in range(1000))]
        b[k] = [round(float(np.mean([r(cen(res['g'][f]), cen(res[k][f])) for f in (0, 1)])), 3)]+[round(float(np.nanpercentile(v, q)), 3) for q in (2.5, 97.5)]
m = o['mute']; o['verdict'] = dict(H1=m['use'][0] >= .5 and m['use'][1] > 0, H2=m['wrong'][2] < 0, H3=m['r2']['facts|gain'] > m['r2']['facts|recognition mixture'], H5=m['r2']['heard|gain'] < m['r2']['facts|gain']/2,
    ranking_flips=np.mean(acc['text'][:2]) > np.mean(acc['sound'][:2]) and acc['text'][2] < acc['sound'][2])
o['verdict'] = {k: bool(v) for k, v in o['verdict'].items()}; print(json.dumps(o, ensure_ascii=False, indent=1)); (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
