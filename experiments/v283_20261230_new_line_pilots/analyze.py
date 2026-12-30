"""Written before any v283 score was read. Usage: analyze.py MODEL. Rules for keeping or dropping each pilot are in README.md. AUC .5 = cannot tell, not affected by a fixed preference for Yes."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm, rankdata
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; model = sys.argv[1]; F = H/model
M = json.loads((H/'manifest.json').read_text()); Q, I, TH = M['questions'], M['inputs'], list(M['things']); Z = {}; TOP = []
for x in I:
    d = json.loads((F/f"{x['id']}.json").read_text()); z = np.full(len(Q), np.nan); TOP += [t >= 0 for t in d['top']]
    for i, v in zip(d['q'], d['z']): z[i] = v[2]-v[3] if 'swap' in Q[i] else v[0]-v[1]
    Z[x['id']] = z
def ix(s, **k): return [i for i, q in enumerate(Q) if q['set'] == s and all(q.get(a) == b for a, b in k.items())]
def auc(p, n): p, n = np.asarray(p), np.asarray(n); r = rankdata(np.r_[p, n]); return (r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n))
rd = lambda v: round(float(v), 3); dp = lambda a: np.sqrt(2)*norm.ppf(np.clip(a, .02, .98)); o = dict(model=model, answer_on_top=rd(np.mean(TOP))); two = lambda z, s, **k: np.mean([z[i]*(-1 if Q[i]['swap'] else 1) for i in ix(s, **k)])
def table(rows, noise, words):
    r = {}; own = lambda x, w: Z[x['id']][ix('is', wording=w, thing=x['thing'])[0]]; N = np.stack([Z[n['id']] for n in noise])
    for w in words:
        a = ix('any', wording=w)[0]; r[f'something? w{w}'] = rd(auc([Z[x['id']][a] for x in rows], N[:, a]))
        r[f'is it there? w{w}'] = rd(np.mean([auc([own(x, w) for x in rows if x['thing'] == t], N[:, ix('is', wording=w, thing=t)[0]]) for t in TH]))
        r[f'this one, not another w{w}'] = rd(np.mean([auc([own(x, w) for x in rows if x['thing'] == t], [Z[x['id']][ix('is', wording=w, thing=t)[0]] for x in rows if x['thing'] != t]) for t in TH]))
        r[f'yes something w{w}'] = rd(np.mean([Z[x['id']][a] > 0 for x in rows])); r[f'yes it is there w{w}'] = rd(np.mean([own(x, w) > 0 for x in rows])); r[f'noise: yes something w{w}'] = rd((N[:, a] > 0).mean()); r[f'noise: yes named w{w}'] = rd((N[:, ix('is', wording=w)] > 0).mean())
        k = [x for x in rows if own(x, w) > 0]; r[f'names it but denies anything is there w{w}'] = [rd(np.mean([Z[x['id']][a] <= 0 for x in k])) if k else None, len(k)]
        an = [x for x in rows if x['thing'] in M['animals']]; j = ix('animal', wording=w)
        if an and not np.isnan(N[:, j]).any(): r[f'an animal? w{w}'] = rd(auc([Z[x['id']][j[0]] for x in an], N[:, j[0]]))
    if not np.isnan(N[:, ix('only')]).any(): r['only noise? (reversed)'] = rd(auc([-Z[x['id']][ix('only')[0]] for x in rows], -N[:, ix('only')[0]])); r['noise or more, A/B'] = rd(auc([-two(Z[x['id']], 'any_choice') for x in rows], [-two(Z[n['id']], 'any_choice') for n in noise]))
    r['which of two, right'] = rd(np.mean([(Z[x['id']][i]*(-1 if Q[i]['swap'] else 1)) > 0 for x in rows for i in ix('which', thing=x['thing'])])); return r
A = [x for x in I if x['pilot'] == 'A' and x['mode'] == 'sound']; noise = [x for x in A if x['thing'] is None]; o['A'] = {str(db): table([x for x in A if x['thing'] and x['db'] == db], noise, (0, 1)) for db in ('clean', 0, -6, -12, -18)}
T = [x for x in I if x['mode'] == 'text' and x['pilot'] == 'A' and x['thing']]; tn = [x for x in I if x['id'] == 'A_text_noise']; o['A']['typed'] = table(T, tn, (0, 1))
B = [x for x in I if x['pilot'] == 'B']; o['B'] = {}
for db in (-6, -14):
    for k in ('one', 'one_long', 'six'): o['B'][f'{db} {k}'] = table([x for x in B if x['thing'] and x['db'] == db and x['look'] == k], [x for x in B if x['thing'] is None and x['look'] == k], (0,))
    o['B'][f'{db} d-prime ratio six/one'] = {m: rd(dp(o['B'][f'{db} six'][m])/dp(o['B'][f'{db} one'][m])) for m in ('something? w0', 'is it there? w0', 'this one, not another w0')}
n = max(q['n'] for q in Q if q['set'] == 'cast')+1; hope = lambda i: np.array([two(Z[i], 'cast', n=k) for k in range(n)]); o['C'] = {}
for m in ('sound', 'text'):
    R = [x for x in I if x['pilot'] == 'C' and x['mode'] == m]; by = {t: np.mean([hope(x['id']) for x in R if x['thing'] == t], 0) for t in dict.fromkeys(x['thing'] for x in R)}; val = {x['thing']: x['valence'] for x in R}
    d = np.mean([v for t, v in by.items() if val[t] > 0], 0)-np.mean([v for t, v in by.items() if val[t] < 0], 0); o['C'][m] = dict(happy_minus_unhappy=rd(d.mean()), questions_in_that_direction=f'{int((d > 0).sum())}/{n}', by_sound={t: rd(v.mean()) for t, v in by.items()})
o['C']['mute'] = rd(hope('mute').mean()); print(json.dumps(o, indent=1, ensure_ascii=False)); (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
