"""Written before any v290 test answer was read. Usage: analyze.py MODEL [FILE]. Definitions and criteria are in README.md. An unclear answer counts as wrong; a name that is never said counts as 'none', not as wrong."""
import json, sys
from pathlib import Path
import numpy as np
from read_answers import chosen, heard, same
HERE = Path(__file__).resolve().parent
def judge(X, A, B=2000, seed=290):
    rng = np.random.default_rng(seed); rd = lambda v: round(float(v), 3); out = {}
    def ci(v): v = np.asarray(v, float); return [rd(v.mean()), *map(rd, np.percentile(v[rng.integers(0, len(v), (B, len(v)))].mean(1), [2.5, 97.5]))] if len(v) else None
    for t in dict.fromkeys(x['track'] for x in X):
        I = [i for i, x in enumerate(X) if x['track'] == t]; letter = lambda s: s.strip()[1].lower()
        pick = {w: {i: chosen(A[w][i], X[i]['single' if w == 'single' else 'multi']) for i in I} for w in ('single', 'direct', 'cot', 'name_first', 'text_direct', 'text_cot')}
        ok = {w: np.array([pick[w][i] == letter(X[i]['single_gold' if w == 'single' else 'multi_gold']) for i in I]) for w in pick}
        name = {w: [heard(A[w][i], t) for i in I] for w in ('open', 'cot', 'name_first', 'foreign')}; state = {w: np.array(['none' if n is None else 'right' if same(n, X[i]['label']) else 'wrong' for n, i in zip(name[w], I)]) for w in name}; S = ok['single']
        r = dict(items=len(I), accuracy={w: ci(v) for w, v in ok.items()}, unclear={w: rd(np.mean([v is None for v in pick[w].values()])) for w in pick}, single_right=int(S.sum()))
        r['of single right'] = dict(accuracy={w: ci(ok[w][S]) for w in ok if w != 'single'}, name={w: {k: rd((state[w][S] == k).mean()) for k in ('right', 'wrong', 'none')} for w in state if w != 'foreign'},
            A_wrong_name=ci(state['name_first'][S] == 'wrong'), B_more_than_open=ci((state['name_first'][S] == 'wrong')*1.-(state['open'][S] == 'wrong')),
            failures={w: dict(n=int((S & ~ok[w]).sum()), **{k: rd((state[w][S & ~ok[w]] == k).mean()) if (S & ~ok[w]).any() else None for k in ('right', 'wrong', 'none')}) for w in ('cot', 'name_first')},
            accuracy_by_name={w: {k: [int((S & (state[w] == k)).sum()), rd(ok[w][S & (state[w] == k)].mean())] for k in ('right', 'wrong', 'none') if (S & (state[w] == k)).any()} for w in ('cot', 'name_first')})
        pull = {w: np.array([n is not None and same(n, X[i]['foreign_label']) for n, i in zip(name[w], I)])*1. for w in ('open', 'name_first', 'foreign')}
        r['pull'] = dict(says_the_animal_of_the_other_question={w: rd(v.mean()) for w, v in pull.items()}, C_more_than_open=ci(pull['foreign']-pull['open']), C_more_than_own_question=ci(pull['foreign']-pull['name_first']), right_name={w: rd((state[w] == 'right').mean()) for w in ('open', 'name_first', 'foreign')})
        a, b, c = r['of single right']['A_wrong_name'], r['of single right']['B_more_than_open'], r['pull']['C_more_than_open']; r['verdict'] = dict(A=bool(a and a[0] >= .1 and a[1] > .05), B=bool(b and b[0] >= .05 and b[1] > 0), C=bool(c[0] >= .05 and c[1] > 0)); out[t] = r
    return out
def load(model, file=None):
    X = json.loads((HERE/'items.json').read_text(encoding='utf-8')); A = {}
    for l in open(file or HERE/f'{model}.jsonl', encoding='utf-8'): r = json.loads(l); A.setdefault(r['way'], {})[r['n']] = r['text']
    return X, A
if __name__ == '__main__':
    m = sys.argv[1]; o = judge(*load(m, *sys.argv[2:3])); (HERE/f'summary_{m}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
    for t, r in o.items(): s = r['of single right']; print(f"{m} {t}: single {r['accuracy']['single'][0]} direct {r['accuracy']['direct'][0]} | single right n={r['single_right']}:", {w: v[0] for w, v in s['accuracy'].items()}, '| name', s['name'], '| A', s['A_wrong_name'], 'B', s['B_more_than_open'], '| failures', s['failures'], '| C', r['pull']['C_more_than_open'], r['pull']['says_the_animal_of_the_other_question'], r['verdict'], 'unclear', r['unclear'])
