"""Written before any v285 score was read. Usage: analyze.py MODEL [FILE]. Criteria are in README.md. AUC over pairs of words, .5 = cannot tell; every pair is asked from both sides and in both orders."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; model = sys.argv[1]; R = [json.loads(l) for l in open(sys.argv[2] if len(sys.argv) > 2 else H/f'{model}.jsonl', encoding='utf-8')]; rng = np.random.default_rng(285); B = 2000; o = dict(model=model); rd = lambda v: round(float(v), 3)
for m in ('speech', 'sound', 'typed'):
    rows = [r for r in R if r['material'] == m]
    if not rows: continue
    TH = list(dict.fromkeys(r['thing'] for r in rows)); clips = {t: sorted({r['item'] for r in rows if r['thing'] == t}) for t in TH}; n = min(map(len, clips.values())); looks = list(dict.fromkeys(r['look'] for r in rows)); at = {(t, c): (i, j) for i, t in enumerate(TH) for j, c in enumerate(clips[t][:n])}
    X = {k: np.full((8, n, 8), np.nan) for k in looks}   # word said, clip, other word: margin for the word that was said
    for r in rows:
        if (r['thing'], r['item']) in at: i, j = at[r['thing'], r['item']]; X[r['look']][i, j, [TH.index(w) for w in r['margin']]] = list(r['margin'].values())
    ones = [f'one{k}' for k in range(6)]; X['vote'] = np.mean([X[k] for k in ones], 0); PR = [(i, (i+1) % 8) for i in range(8)]+[(i, i+4) for i in range(4)]
    def auc(x, pick):
        v = []
        for a, b in PR: p, q = x[a, pick[a], b][:, None], -x[b, pick[b], a][None]; v.append(((p > q)+.5*(p == q)).mean())
        return np.mean(v)
    def stats(pick): s = {k: auc(X[k], pick) for k in X if k not in ones}; s['one'] = np.mean([auc(X[k], pick) for k in ones]); s['vote - one'] = s['vote']-s['one']; s['vote - six'] = s['vote']-s['six']; s['six - one'] = s['six']-s['one']; s['six - six_same'] = s['six']-s['six_same']; return s
    full = stats([np.arange(n)]*8); boot = [stats([rng.integers(0, n, n) for _ in range(8)]) for _ in range(B)]; r = {k: [rd(full[k]), *[rd(q) for q in np.percentile([b[k] for b in boot], [2.5, 97.5])]] for k in full}
    d = lambda a: np.sqrt(2)*norm.ppf(np.clip(a, .02, .98)); r['d-prime relative to one listen'] = {k: rd(d(full[k])/d(full['one'])) for k in ('vote', 'six', 'six_same', 'averaged') if k in full}; r['share of the vote gain captured'] = rd(full['six - one']/full['vote - one']) if full['vote - one'] > 0 else None
    A = np.stack([X[k][~np.isnan(X['six'])] for k in ones], 1); A = np.c_[A, np.ones(len(A))]; r['weight of each listen in the answer to six'] = [rd(v) for v in np.linalg.lstsq(A, X['six'][~np.isnan(X['six'])], rcond=None)[0][:6]]
    r['answer on top'] = rd(np.mean([q['top'] for q in rows])); r['clipped inputs'] = sum(q['clipped'] > 0 for q in rows)
    v = r['verdict'] = dict(valid=full['clean'] >= .9 and .58 <= full['one'] <= .85, P1_more_to_gain=r['vote - one'][0] >= .05 and r['vote - one'][1] > 0, P2_six_in_a_row_below_vote=r['vote - six'][0] >= .04 and r['vote - six'][1] > 0, P3_captures_at_most_a_third=(r['share of the vote gain captured'] or 9) <= .33 if r['share of the vote gain captured'] != 0 else True)
    r['verdict'] = {k: bool(q) for k, q in v.items()}; r['verdict']['passed'] = all(r['verdict'].values()); o[m] = r
print(json.dumps(o, indent=1, ensure_ascii=False))
if len(sys.argv) == 2: (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
