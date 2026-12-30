"""Written before any v289 score was read. Usage: analyze.py MODEL [FILE]. Criteria are in README.md.
For every character: AUC = how well the lean tells recordings of reading 1 from recordings of reading 2 (.5 = cannot tell; a fixed taste for one meaning cancels). diff = mean of diff1 and diff2, which use the same two meanings as 'same', each once, next to a meaning written with another character."""
import json, sys
from pathlib import Path
import numpy as np
def judge(rows, words, B=4000, seed=289):
    W = {w['c']: w for w in words if w['use'] == 'test'}; C = list(W); rd = lambda v: round(float(v), 3); rng = np.random.default_rng(seed)
    def auc(c, mode, q): p, n = (np.array([r['margin'][q] for r in rows if r['c'] == c and r['use'] == 'test' and r['mode'] == mode and r['reading'] == k]) for k in (1, 2)); return ((p[:, None] > n[None])+.5*(p[:, None] == n[None])).mean()
    A = {(m, q): np.array([auc(c, m, q) for c in C]) for m in ('audio', 'typed') for q in ('same', 'diff1', 'diff2', 'diff3')+(('sound',) if m == 'audio' else ())}
    for m in ('audio', 'typed'): A[m, 'diff'] = (A[m, 'diff1']+A[m, 'diff2'])/2
    known = np.all([A['typed', q] >= .75 for q in ('same', 'diff1', 'diff2')], 0); every = np.ones(len(C), bool); tone = np.array([W[c]['x'][:-1] == W[c]['y'][:-1] for c in C]); merged = np.array([W[c]['merged'] for c in C])
    def ci(v): v = np.asarray(v); return [rd(v.mean()), *map(rd, np.percentile(v[rng.integers(0, len(v), (B, len(v)))].mean(1), [2.5, 97.5]))] if len(v) else None
    gap = A['audio', 'diff']-A['audio', 'same']; gap_typed = A['typed', 'diff']-A['typed', 'same']; r = {}
    for name, k in dict(known=known, all=every, known_tone_only=known & tone, known_other_sounds=known & ~tone, known_merged=known & merged).items():
        r[name] = dict(characters=int(k.sum()), **{f'{m} {q}': ci(A[m, q][k]) for m, q in A}, gap=ci(gap[k]), gap_typed=ci(gap_typed[k]), gap_beyond_typed=ci((gap-gap_typed)[k]))
    n, g, b = r['known']['characters'], r['known']['gap'], r['all']['gap_beyond_typed']; v = dict(valid=n >= 15 and r['known']['audio diff'][0] >= .7, P1_same_spelling_is_worse=n > 0 and g[0] >= .15 and g[1] > 0, P2_beyond_word_knowledge=b[1] > 0); r['verdict'] = {k: bool(q) for k, q in v.items()}; r['verdict']['passed'] = all(r['verdict'].values())
    r['per_character'] = {c: {f'{m} {q}': rd(A[m, q][i]) for m, q in A} for i, c in enumerate(C)}; r['A or B on top'] = {m: rd(np.mean([q['top'] for q in rows if q['mode'] == m])) for m in ('audio', 'typed')}; return r
if __name__ == '__main__':
    H = Path(__file__).resolve().parent; model = sys.argv[1]; R = [json.loads(l) for l in open(sys.argv[2] if len(sys.argv) > 2 else H/f'{model}.jsonl', encoding='utf-8')]; o = dict(model=model, **judge(R, json.loads((H/'items.json').read_text(encoding='utf-8'))['words'])); (H/f'summary_{model}.json').write_text(json.dumps(o, ensure_ascii=False, indent=1)+'\n', encoding='utf-8', newline='\n'); o.pop('per_character'); print(json.dumps({k: o[k] for k in ('model', 'known', 'verdict', 'A or B on top')})); print('all characters', json.dumps(o['all']))
