"""Post hoc, written after the v282 result was known. Usage: posthoc.py
How much of the push that the typed name gives, away from the silent answer, does the sound also give?
kept = sum(heard push * typed push) / sum(typed push ** 2), separately for facts that are true (typed pushes up) and false (typed pushes down).
Same measure on v282 (ten things) and on the earlier animal data of v274/v275. Only recordings whose own name is accepted in both wordings."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; E = H.parent; rng = np.random.default_rng(2820); B = 2000; out = {}
V74, V75 = next(E.glob('v274_*')), next(E.glob('v275_*'))
def new(m):
    M = json.loads((H/'manifest.json').read_text()); Q, TH, Z = M['questions'], M['things'], {}
    for x in M['inputs']:
        d = json.loads((H/m/f"{x['id']}.json").read_text()); z = np.full(len(Q), np.nan); z[d['q']] = [v[0]-v[1] for v in d['z']]; Z[x['id']] = z
    f = np.array([q['kind'] == 'fact' for q in Q]); own = np.array([q.get('owner') for q in Q]); isa = np.array([q['kind'] == 'isa' for q in Q])
    return M['inputs'], Z, TH, 'thing', f, np.array([np.where(own == t, 1, -1) for t in TH]), [isa & (own == t) for t in TH]
def old(F, sub):
    M = json.loads((F/'manifest.json').read_text(encoding='utf-8')); Q, TH = M['questions'], list(M['truth']); Z = {}
    for x in M['inputs']: z = np.array(json.loads((F/sub/f"{x['id']}.json").read_text())['z']); Z[x['id']] = z[:, 0]-z[:, 1]
    kind, prop, word = (np.array([q[k] for q in Q]) for k in ('kind', 'prop', 'wording'))
    return M['inputs'], Z, TH, 'animal', (kind == 'fact') & (word < 2), np.array([[0 if t is None else 1 if t else -1 for t in M['truth'][a]] for a in TH]), [(kind == 'isa') & (prop == k) for k in range(len(TH))]
for name, sets in dict(omni=[new('omni'), old(V74, 'omni')], omni7b=[new('omni7b'), old(V75, 'omni7b')], qwen2_audio=[new('qwen2_audio'), old(V75, 'qwen2_audio')], audio_flamingo3=[new('audio_flamingo3'), old(V75, 'audio_flamingo3')]).items():
    for lab, (I, Z, TH, key, f, SG, isa) in zip(('v282 ten things', 'v274/v275 animals'), sets):
        z0 = Z[next(x['id'] for x in I if x['mode'] == 'mute')]; r = dict()
        for mode in ('tts', 'sound'):
            P = []
            for x in I:
                if x['mode'] != mode: continue
                k = TH.index(x[key]); z = Z[x['id']]
                if not (z[isa[k]] > 0).all(): continue
                t = Z[next(y['id'] for y in I if y['mode'] == 'text' and y[key] == x[key])]; D, e = t-z0, z-z0
                P.append([k]+[v for s in (1, -1) for c in [f & (SG[k] == s) & (D*s > 0)] for v in ((e[c]*D[c]).sum(), (D[c]**2).sum())])
            if not P: continue
            P = np.array(P); g = lambda p: np.array([p[:, 1].sum()/p[:, 2].sum(), p[:, 3].sum()/p[:, 4].sum()]); ks = np.unique(P[:, 0]); by = {k: P[P[:, 0] == k] for k in ks}
            b = np.array([(lambda v: v[0]-v[1])(g(np.concatenate([(lambda q: q[rng.integers(0, len(q), len(q))])(by[k]) for k in rng.choice(ks, len(ks))]))) for _ in range(B)]); u = g(P)
            r[mode] = dict(clips=len(P), kept_yes=round(float(u[0]), 3), kept_no=round(float(u[1]), 3), yes_minus_no=[round(float(q), 3) for q in (u[0]-u[1], *np.percentile(b, [2.5, 97.5]))])
        out.setdefault(name, {})[lab] = r; print(name.ljust(16), lab.ljust(18), json.dumps(r))
(H/'summary_posthoc.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
