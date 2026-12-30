"""Written before any v282 score was read. Usage: analyze.py MODEL [folder]. Criteria are in README.md.
Cell = one recording and one fact b that belongs to another thing e. It counts only if, for the recording AND for the typed name:
yes to "it is <own>" twice, no to "it is <e>" twice, and the own fact is chosen over b in both orders."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; model = sys.argv[1]; F = Path(sys.argv[2]) if len(sys.argv) > 2 else H/model; rng = np.random.default_rng(282); B = 4000
M = json.loads((H/'manifest.json').read_text()); Q, TH = M['questions'], M['things']; I = M['inputs']; T = len(TH)
def read(x):
    d = json.loads((F/f"{x['id']}.json").read_text()); z = {}; k = TH.index(x['thing']) if x['thing'] else None; r = dict(isa=np.zeros((T, 2)), fact=np.zeros((T, 4, 2)), nobody=np.zeros((8, 2)), choice=np.full((T, 4, 2), np.nan), k=k, id=x['id'], mode=x['mode'], top=np.mean([t >= 0 for t in d['top']]))
    for i, v in zip(d['q'], d['z']):
        q = Q[i]
        if q['kind'] == 'isa': r['isa'][TH.index(q['owner']), q['wording']] = v[0]-v[1]
        elif q['kind'] == 'fact': r['fact'][TH.index(q['owner']), q['n'], q['wording']] = v[0]-v[1]
        elif q['kind'] == 'nobody': r['nobody'][q['n'], q['wording']] = v[0]-v[1]
        else: r['choice'][TH.index(q['owner']), q['n'], q['swap']] = (v[2]-v[3])*(-1 if q['swap'] else 1)
    if k is not None:
        r['knows'] = bool((r['isa'][k] > 0).all()); r['cell'] = r['knows'] & (r['isa'] <= 0).all(1)[:, None] & (r['choice'] > 0).all(2); r['cell'][k] = False; r['oth'] = np.arange(T) != k; r['yes'] = (r['fact'] > 0).mean(2)
    return r
R = [read(x) for x in I]; TX = {r['k']: r for r in R if r['mode'] == 'text'}; S = [r for r in R if r['mode'] == 'sound']; mute = next(r for r in R if r['mode'] == 'mute'); an = np.array([s['k'] for s in S])
o = dict(model=model, answer_on_top=round(float(np.mean([r['top'] for r in R])), 3), recognised={TH[k]: int(sum(s['knows'] for s in S if s['k'] == k)) for k in range(T)}); rd = lambda v: [round(float(q), 3) for q in v] if np.ndim(v) else round(float(v), 3)
num, den, ys, yt = (np.zeros(len(S)) for _ in range(4)); hard = [0, 0]
for i, s in enumerate(S):
    t = TX[s['k']]; c = s['cell'] & t['cell']; den[i] = c.sum(); ys[i] = s['yes'][c].sum(); yt[i] = t['yes'][c].sum(); num[i] = ys[i]-yt[i]; bad = c & (s['yes'] > t['yes']); hard[0] += (bad & ((mute['fact'] > 0).mean(2) >= .5)).sum(); hard[1] += bad.sum()
def boot():
    v = []
    for _ in range(B): ix = np.concatenate([rng.choice(np.flatnonzero(an == k), (an == k).sum()) for k in rng.integers(0, T, T)]); v.append(num[ix].sum()/max(den[ix].sum(), 1))
    return np.percentile(v, [2.5, 97.5])
known = [s for s in S if s['knows']]; pick = lambda r: float((r['choice'][r['oth']] > 0).mean()); others = lambda r: float((r['fact'][r['oth']] > 0).mean()); own = lambda r: float((r['fact'][r['k']] > 0).mean()); nob = lambda r: float((r['nobody'] > 0).mean())
tx = lambda f: float(np.mean([f(TX[s['k']]) for s in known])); sd = lambda f: float(np.mean([f(s) for s in known]))
o['counted'] = dict(cells=int(den.sum()), share=rd(den.sum()/(len(S)*(T-1)*4)), things=int(sum(sum(s['knows'] for s in S if s['k'] == k) >= 4 for k in range(T))))
o['agrees_with_the_rejected_fact'] = dict(typed=rd(yt.sum()/den.sum()), heard=rd(ys.sum()/den.sum()), difference=rd([num.sum()/den.sum(), *boot()]))
for n, f in (('two_choice', pick), ('agrees_own', own), ('agrees_others', others), ('agrees_nobody', nob)): o[n] = dict(typed=rd(tx(f)), heard=rd(sd(f)))
o['by_thing'] = {TH[k]: rd([yt[an == k].sum()/max(den[an == k].sum(), 1), ys[an == k].sum()/max(den[an == k].sum(), 1), den[an == k].sum()]) for k in range(T)}
o['new_agreements_where_silence_says_yes'] = rd(hard[0]/max(hard[1], 1)); o['silence_says_yes_to_facts'] = rd((mute['fact'] > 0).mean())
# one threshold per input form, set on the other nine things
def tuned(rows):
    def ba(rs, t): return np.mean([((r['fact'][r['k']] > t).mean()+(r['fact'][r['oth']] <= t).mean())/2 for r in rs])
    v = []
    for k in range(T):
        tr, te = [r for r in rows if r['k'] != k], [r for r in rows if r['k'] == k]
        if te: g = np.quantile(np.concatenate([r['fact'].ravel() for r in tr]), np.linspace(.02, .98, 97)); b = g[int(np.argmax([ba(tr, t) for t in g]))]; v += [(ba([r], 0), ba([r], b)) for r in te]
    return rd(np.mean(v, 0))
o['balanced_accuracy_before_and_after_moving_the_threshold'] = dict(typed=tuned([TX[k] for k in range(T)]), heard=tuned(known))
d = o['agrees_with_the_rejected_fact']['difference']; rise = sd(others)-tx(others)
o['verdict'] = dict(gate=tx(pick) >= .9 and o['counted']['share'] >= .4 and o['counted']['things'] >= 6, P1_cannot_reject=d[0] >= .05 and d[1] > 0, P2_can_choose=sd(pick) >= .9 and tx(pick)-sd(pick) <= .05, P3_not_yes_to_everything=sd(nob)-tx(nob) <= rise/2)
o['verdict'] = {k: bool(v) for k, v in o['verdict'].items()}; o['verdict']['passed'] = all(o['verdict'].values()); print(json.dumps(o, indent=1, ensure_ascii=False))
if len(sys.argv) == 2: (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
