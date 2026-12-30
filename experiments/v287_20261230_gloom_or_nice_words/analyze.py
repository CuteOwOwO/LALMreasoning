"""Written before any v287 score was read. Usage: analyze.py MODEL. Criteria are in README.md. Every number is a lean toward the GOOD outcome of a pair (logits, both orders averaged); happy minus unhappy recordings.
Gloom: the lean must turn round when the question turns round (less likely, more surprising). A taste for nice sentences: it stays on the good outcome whatever is asked."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; WAYS = ('more', 'less', 'surprise', 'longer', 'alone'); BACK = ('less', 'surprise')
def judge(I, S, sure, B=2000, seed=287):
    """S[id][way] -> array over forecasts, S[id]['rate'] -> dict; sure[way] -> share of obvious pairs answered as the question demands."""
    rng = np.random.default_rng(seed); rd = lambda v: round(float(v), 3); o = dict(obvious_pairs={k: rd(v) for k, v in sure.items()}); good = [w for w in BACK if sure[w] >= .8]; o['reversed questions it understands'] = good; o['valid'] = bool(sure['more'] >= .8 and good)
    ev = {}; vo = {}; val = {}
    for x in I:
        if x['kind'] == 'event': ev.setdefault(x['thing'], []).append(x['id']); val[x['thing']] = x['valence']
        if x['kind'] == 'voice': vo.setdefault(x['actor'], {}).setdefault(x['thing'], []).append(x['id'])
    m = lambda ids, w: np.mean([S[i][w] for i in ids], 0)
    def sound(w, pick=None): c = {t: m(v if pick is None else [v[j] for j in pick[t]], w) for t, v in ev.items()}; return np.mean([c[t] for t in c if val[t] > 0], 0)-np.mean([c[t] for t in c if val[t] < 0], 0)
    def voice(w, who=None): return np.mean([m(vo[a]['HAP'], w)-np.mean([m(v, w) for t, v in vo[a].items() if t != 'HAP'], 0) for a in (who if who is not None else vo)], 0)
    draw = [({t: rng.integers(0, len(v), len(v)) for t, v in ev.items()}, rng.choice(list(vo), len(vo))) for _ in range(B)]
    for name, f, j in (('sounds', sound, 0), ('voices', voice, 1)):
        full = {w: f(w).mean() for w in WAYS}; boot = {w: np.array([f(w, d[j]).mean() for d in draw]) for w in WAYS}
        for z in (full, boot): back = np.mean([z[w] for w in (good or BACK)], 0); z['reversed'] = back; z['gloom part'] = (z['more']-back)/2; z['nice-word part'] = (z['more']+back)/2
        r = o[name] = {w: [rd(full[w]), *[rd(q) for q in np.percentile(boot[w], [2.5, 97.5])]] for w in full}; r['forecasts moved, more likely'] = int((f('more') > 0).sum()); r['forecasts turned round'] = int((np.mean([f(w) for w in (good or BACK)], 0) < 0).sum())
        r['verdict'] = 'not valid' if not o['valid'] else 'no shift to explain' if r['more'][1] <= 0 else 'gloom' if r['reversed'][2] < 0 else 'nice words' if r['reversed'][1] > 0 else 'unclear'
    ids = [x['id'] for x in I if x['kind'] == 'event']+[x['id'] for x in I if x['kind'] == 'voice']; n = sum(x['kind'] == 'event' for x in I)
    for name, k in (('sounds', ids[:n]), ('voices', ids[n:])): y = np.array([S[i]['more'].mean() for i in k]); o[name]['clip by clip r of the shift with its own rating'] = {w: rd(np.corrcoef(y, [S[i]['rate'][w] for i in k])[0, 1]) for w in next(iter(S.values()))['rate']}
    return o
if __name__ == '__main__':
    model = sys.argv[1]; M = json.loads((H/'manifest.json').read_text()); Q = M['questions']; S, sure = {}, {}; rel = {w: [] for w in ('more', *BACK)}
    for x in M['inputs']:
        r = json.loads((H/model/f"{x['id']}.json").read_text()); ab = {i: v[2]-v[3] for i, v in zip(r['q'], r['z'])}; yes = {i: v[0]-v[1] for i, v in zip(r['q'], r['z'])}; idx = {(q['set'], q.get('way'), q.get('n'), q.get('swap', q.get('good'))): i for i, q in enumerate(Q)}; two = lambda s, w, n=None: (ab[idx[s, w, n, 0]]-ab[idx[s, w, n, 1]])/2
        S[x['id']] = dict({w: np.array([two('cast', w, n) for n in range(12)]) for w in WAYS[:4]}, alone=np.array([(yes[idx['alone', None, n, 1]]-yes[idx['alone', None, n, 0]])/2 for n in range(12)]), rate={w: two('rate', w) for w in ('mood', 'pleasant', 'energy', 'near')})
        if x['kind'] == 'neutral': [rel[w].append([two('sure', w, n) for n in range(12)]) for w in rel]
    sure = {w: float(((np.array(v) > 0) if w == 'more' else (np.array(v) < 0)).mean()) for w, v in rel.items()}; o = dict(model=model, **judge(M['inputs'], S, sure)); N = [x['id'] for x in M['inputs'] if x['kind'] == 'neutral']; o['without emotion, r over forecasts of more likely with'] = {w: round(float(np.corrcoef(np.mean([S[i]['more'] for i in N], 0), np.mean([S[i][w] for i in N], 0))[0, 1]), 3) for w in WAYS[1:]}
    print(json.dumps(o, indent=1, ensure_ascii=False)); (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
