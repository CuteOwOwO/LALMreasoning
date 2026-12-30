"""Post hoc re-analysis of v274 and v275, no new model runs. Usage: analyze.py
Every prediction for a fact uses only the other half of the facts (gain, mishearing weights) or other clips.
fade:    silence + gain * (typed name - silence), one gain per clip
mishear: weighted mix (weights >= 0, sum 1) of the typed answers of all seven animals, free weights per clip"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; E = H.parent; rng = np.random.default_rng(281); B = 2000
V74, V75 = next(E.glob('v274_*')), next(E.glob('v275_*')); out = {}
RUNS = dict(omni=(V74, 'omni'), omni7b=(V75, 'omni7b'), qwen2_audio=(V75, 'qwen2_audio'), audio_flamingo3=(V75, 'audio_flamingo3'), voxtral=(V75, 'voxtral_16k'))
bal = lambda z, s: np.mean([((z*s) > 0)[s > 0].mean(), ((z*s) > 0)[s < 0].mean()])
for model, (folder, sub) in RUNS.items():
    M = json.loads((folder/'manifest.json').read_text(encoding='utf-8')); I, Q = M['inputs'], M['questions']; AN = list(M['truth'])
    Z = {x['id']: (lambda z: z[:, 0]-z[:, 1])(np.array(json.loads((folder/sub/f"{x['id']}.json").read_text())['z'])) for x in I}
    kind, prop, word = (np.array([q[k] for q in Q]) for k in ('kind', 'prop', 'wording')); use = (kind == 'fact') & (word < 2); isa = kind == 'isa'
    SG = np.array([[0 if t is None else 1 if t else -1 for t in M['truth'][a]] for a in AN]); TT = np.stack([Z[f'text_{a}'] for a in AN]); z0 = Z['mute']
    S = [x for x in I if x['mode'] == 'sound']; an = np.array([AN.index(x['animal']) for x in S]); X = np.stack([Z[x['id']] for x in S]); n = len(S)
    P = {k: np.zeros((n, len(Q))) for k in ('silence', 'typed name', 'fade', 'mishear', 'other clips of the same animal', 'sound with the fade undone')}
    for f in (0, 1):
        cal, te = use & (prop % 2 == f), use & (prop % 2 != f)
        for i in range(n):
            D, e = TT[an[i]]-z0, X[i]-z0; g = (e[cal]*D[cal]).sum()/(D[cal]**2).sum(); w, _ = nnls(np.vstack([TT[:, cal].T, 100*np.ones(7)]), np.r_[X[i][cal], 100])
            same = (an == an[i]) & (np.arange(n) != i)
            for k, v in (('silence', z0), ('typed name', TT[an[i]]), ('fade', z0+g*D), ('mishear', w@TT), ('other clips of the same animal', X[same].mean(0)), ('sound with the fade undone', z0+e/max(g, .1))): P[k][i][te] = v[te]
    X, T, s = X[:, use], TT[an][:, use], SG[an][:, use]; P = {k: v[:, use] for k, v in P.items()}; flip = (X > 0) != (T > 0)
    acc = {k: np.array([bal(v[i], s[i]) for i in range(n)]) for k, v in dict(P, sound=X).items()}
    def stats(ix):
        y = X[ix]; c = y-y.mean(0); o = {}
        for k in P:
            v = P[k][ix]; o[k, 'r2'] = 1-((y-v)**2).sum()/((y-y.mean())**2).sum(); o[k, 'r2 within question'] = 1-((c-(v-v.mean(0)))**2).sum()/(c**2).sum(); o[k, 'accuracy'] = acc[k][ix].mean()
            o[k, 'share of accuracy gap'] = (acc['typed name'][ix].mean()-acc[k][ix].mean())/(acc['typed name'][ix].mean()-acc['sound'][ix].mean()); fl = flip[ix]; o[k, 'flips caught'] = ((v > 0) != (T[ix] > 0))[fl].mean()
        o['sound', 'accuracy'] = acc['sound'][ix].mean(); o['fade minus mishear', 'r2'] = o['fade', 'r2']-o['mishear', 'r2']; o['fade minus mishear', 'r2 within question'] = o['fade', 'r2 within question']-o['mishear', 'r2 within question']; return o
    full = stats(np.arange(n)); boot = [stats(np.concatenate([rng.choice(np.flatnonzero(an == a), (an == a).sum()) for a in range(7)])) for _ in range(B)]
    r = out[model] = dict(clips=n, flips=round(float(flip.mean()), 3), recognised=round(float(np.mean([np.argmax([Z[S[i]['id']][isa & (prop == e)].mean() for e in range(7)]) == an[i] for i in range(n)])), 3))
    for k in full: r.setdefault(k[0], {})[k[1]] = [round(float(q), 3) for q in (full[k], *np.percentile([b[k] for b in boot], [2.5, 97.5]))]
    print(f"== {model}  clips {n}  recognised {r['recognised']}  flips {r['flips']}")
    for k, m in (('silence', 'r2'), ('typed name', 'r2'), ('fade', 'r2'), ('mishear', 'r2'), ('fade minus mishear', 'r2'), ('fade', 'r2 within question'), ('mishear', 'r2 within question'), ('fade minus mishear', 'r2 within question'), ('other clips of the same animal', 'r2'), ('typed name', 'accuracy'), ('sound', 'accuracy'), ('sound with the fade undone', 'accuracy'), ('fade', 'share of accuracy gap'), ('mishear', 'share of accuracy gap'), ('other clips of the same animal', 'share of accuracy gap'), ('fade', 'flips caught'), ('mishear', 'flips caught'), ('other clips of the same animal', 'flips caught')): print(f'   {k:32s} {m:24s}', r[k][m])
(H/'summary.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
