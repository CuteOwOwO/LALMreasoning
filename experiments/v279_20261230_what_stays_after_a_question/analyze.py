"""Written before any v279 score was read. Usage: analyze.py MODEL [folder]. Criteria are in README.md."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; model = sys.argv[1]; F = Path(sys.argv[2]) if len(sys.argv) > 2 else H/'scores'; rng = np.random.default_rng(279)
R = [json.loads(l) for l in open(F/f'{model}.jsonl')]; ids = sorted({r['id'] for r in R}); who = {r['id']: r['speaker'] for r in R}; SP = sorted(set(who.values())); ATT = ['words', 'voice', 'animal']; Q1 = ['words', 'voice', 'animal', 'listen', 'unrelated', 'everything']
z = {}
for r in R: z.setdefault((r['q1'], r['q2'], r['access'], r['id']), []).append(r['margin'])
assert all(len(v) == 2 for v in z.values())
OK = {k: float(np.mean([v > 0 for v in z[k]])) for k in z}      # share of the two answer orders that are right
MG = {k: float(np.mean(z[k])) for k in z}                         # margin averaged over both orders, so a fixed liking for A cancels
PAIR = {k: float(MG[k] > 0) for k in z}
def vec(T, a, b, c): return np.array([np.mean([T[a, b, c, i] for i in ids if who[i] == s]) for s in SP])
def ci(v): v = np.asarray(v); b = v[rng.integers(len(v), size=(5000, len(v)))].mean(1); return [round(float(x), 3) for x in (v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))]
o = dict(model=model, clips=len(ids), speakers=len(SP), ab_on_top=round(float(np.mean([r['top'] for r in R])), 3))
kept = {b: np.mean([vec(PAIR, a, b, 'kept') for a in Q1], 0) for b in ATT}; never = {b: vec(PAIR, 'listen', b, 'never') for b in ATT}
o['kept'] = {b: round(float(v.mean()), 3) for b, v in kept.items()}; o['never'] = {b: round(float(v.mean()), 3) for b, v in never.items()}
use = [b for b in ATT if kept[b].mean() >= .85 and never[b].mean() <= .65]; o['usable'] = use
o['cut'] = {b: {a: round(float(vec(PAIR, a, b, 'cut').mean()), 3) for a in Q1} for b in ATT}; o['cut, each order scored alone'] = {b: {a: round(float(vec(OK, a, b, 'cut').mean()), 3) for a in Q1} for b in ATT}
o['kept by first question'] = {b: {a: round(float(vec(PAIR, a, b, 'kept').mean()), 3) for a in Q1} for b in ATT}
if len(use) >= 2:
    def group(T, c): return np.mean([np.mean([vec(T, a, b, 'cut') for a in c(b)], 0) for b in use], 0)
    G = dict(asked=lambda b: [b], other=lambda b: [a for a in ATT if a != b], unrelated=lambda b: ['unrelated'], listen=lambda b: ['listen'], everything=lambda b: ['everything'])
    acc = {g: group(PAIR, c) for g, c in G.items()}; mar = {g: group(MG, c) for g, c in G.items()}; K, N = np.mean([kept[b] for b in use], 0), np.mean([never[b] for b in use], 0)
    def ret(v):
        d = [((v[i]-N[i]).mean())/((K[i]-N[i]).mean()) for i in rng.integers(len(SP), size=(5000, len(SP)))]; return [round(float(x), 3) for x in ((v-N).mean()/(K-N).mean(), np.percentile(d, 2.5), np.percentile(d, 97.5))]
    o['retention'] = {g: ret(v) for g, v in acc.items()}; o['accuracy after the cut'] = {g: ci(v) for g, v in acc.items()}
    o['R1 asked minus unrelated'] = ci(acc['asked']-acc['unrelated']); o['R1b asked minus other'] = ci(acc['asked']-acc['other']); o['R3 other minus unrelated'] = ci(acc['other']-acc['unrelated']); o['R4 everything minus asked'] = ci(acc['everything']-acc['asked'])
    o['margins'] = {g: round(float(v.mean()), 2) for g, v in mar.items()}
    a, m = o['retention']['asked'][0], o['retention']['other'][0]
    o['verdict'] = 'only the answer' if a >= .6 and m <= .25 and o['R1b asked minus other'][1] > 0 else 'a general description' if m >= .6 else 'nothing much' if a <= .25 else 'in between'
    o['R3 asking one thing hurts the others'] = bool(o['R3 other minus unrelated'][2] < 0)
else: o['verdict'] = 'not interpretable'
print(json.dumps(o, ensure_ascii=False, indent=1)); (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
