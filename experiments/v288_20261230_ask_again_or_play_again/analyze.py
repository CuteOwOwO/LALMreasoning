"""Written before any v288 score was read. Usage: analyze.py MODEL [FILE]. Criteria are in README.md. AUC over pairs of words, .5 = cannot tell; every pair is asked from both sides and in both orders."""
import json, sys
from pathlib import Path
import numpy as np
LOOKS = ('ask1', 'ask2', 'ask3', 'other_question', 'please_listen', 'play2', 'easier', 'clean'); PR = [(i, (i+1) % 8) for i in range(8)]+[(i, i+4) for i in range(4)]
def judge(rows, B=2000, seed=288):
    rng = np.random.default_rng(seed); rd = lambda v: round(float(v), 3); T = list(dict.fromkeys(r['thing'] for r in rows)); clips = {t: sorted({r['item'] for r in rows if r['thing'] == t}) for t in T}; at = {(r['look'], r['item']): r['margin'] for r in rows}
    M = {k: {(a, b): np.array([at[k, i][T[b]] for i in clips[T[a]]]) for x, y in PR for a, b in ((x, y), (y, x))} for k in LOOKS}
    def auc(k, pick):
        v = []
        for a, b in PR: p, q = M[k][a, b][pick[a]][:, None], -M[k][b, a][pick[b]][None]; v.append(((p > q)+.5*(p == q)).mean())
        return np.mean(v)
    def stats(pick): s = {k: auc(k, pick) for k in LOOKS}; s.update({'ask2 - ask1': s['ask2']-s['ask1'], 'ask3 - ask1': s['ask3']-s['ask1'], 'play2 - ask1': s['play2']-s['ask1'], 'easier - ask1': s['easier']-s['ask1'], 'ask2 - other_question': s['ask2']-s['other_question'], 'ask2 - please_listen': s['ask2']-s['please_listen'], 'ask2 - play2': s['ask2']-s['play2']}); return s
    n = [len(clips[t]) for t in T]; full = stats([np.arange(k) for k in n]); boot = [stats([rng.integers(0, k, k) for k in n]) for _ in range(B)]; r = {k: [rd(full[k]), *[rd(q) for q in np.percentile([b[k] for b in boot], [2.5, 97.5])]] for k in full}
    r['asking twice is worth, dB'] = rd(3*full['ask2 - ask1']/full['easier - ask1']) if full['easier - ask1'] > .02 else None; r['answer on top'] = {k: rd(np.mean([q['top'] for q in rows if q['look'] == k])) for k in LOOKS}
    v = dict(valid=full['clean'] >= .9 and .58 <= full['ask1'] <= .85, P1_asking_twice_helps=full['ask2 - ask1'] >= .03 and r['ask2 - ask1'][1] > 0, P2_more_than_other_text=r['ask2 - other_question'][1] > 0 and r['ask2 - please_listen'][1] > 0, P3_more_than_playing_twice=r['ask2 - play2'][1] > 0); r['verdict'] = {k: bool(q) for k, q in v.items()}; r['verdict']['passed'] = all(r['verdict'].values()); return r
if __name__ == '__main__':
    H = Path(__file__).resolve().parent; model = sys.argv[1]; R = [json.loads(l) for l in open(sys.argv[2] if len(sys.argv) > 2 else H/f'{model}.jsonl', encoding='utf-8')]; o = dict(model=model, **{m: judge([r for r in R if r['material'] == m]) for m in ('speech', 'sound', 'typed') if any(r['material'] == m for r in R)})
    print(json.dumps(o, indent=1))
    if len(sys.argv) == 2: (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
