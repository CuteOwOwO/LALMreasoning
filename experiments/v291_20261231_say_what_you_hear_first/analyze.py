"""Written before any v291 test answer was read. Usage: analyze.py MODEL. Reads answers with the v290 rules; the only change is that answer=b counts as Answer: b. An unclear answer counts as wrong; the same comparison on readable answers only is reported next to it."""
import importlib.util, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; OLD = next(HERE.parent.glob('v290_*')); _s = importlib.util.spec_from_file_location('v290_read', OLD/'read_answers.py'); R = importlib.util.module_from_spec(_s); _s.loader.exec_module(R)
chosen = lambda t, q: R.chosen(re.sub(r'(answer)\s*=\s*', r'\1: ', t, flags=re.I), q)   # Audio Flamingo 3 writes answer=b (seen in the smoke test)
def judge(X, A, single, B=4000, seed=291):
    """X items, A[way][i] answers, single[i] True if the Single question was right."""
    rng = np.random.default_rng(seed); rd = lambda v: round(float(v), 3); out = {}
    def ci(v): v = np.asarray(v, float); return [rd(v.mean()), *map(rd, np.percentile(v[rng.integers(0, len(v), (B, len(v)))].mean(1), [2.5, 97.5]))]
    def table(I, ways): p = {w: [chosen(A[w][i], X[i]['multi']) for i in I] for w in ways}; return {w: np.array([a == X[i]['multi_gold'][1].lower() for a, i in zip(v, I)])*1. for w, v in p.items()}, {w: np.array([a is not None for a in v]) for w, v in p.items()}
    passed = lambda c: bool(c[0] >= .05 and c[1] > 0)
    I = [i for i, x in enumerate(X) if x['track'] == 'Gender' and single[i]]; W = ('cot', 'name_first', 'count_first', 'words_first'); ok, read = table(I, W); d = {}
    for k, w in dict(D='cot', E='count_first', F='words_first').items(): b = read['name_first'] & read[w]; d[k] = dict(name_first_minus=w, all=ci(ok['name_first']-ok[w]), readable_only=[int(b.sum()), *ci((ok['name_first']-ok[w])[b])])
    out['Gender'] = dict(single_right=[len(I), sum(x['track'] == 'Gender' for x in X)], accuracy={w: ci(ok[w]) for w in W}, unclear={w: rd(1-read[w].mean()) for w in W}, says_right_gender_first=rd(np.mean([R.heard(A['name_first'][i], 'Gender') == X[i]['label'] for i in I])), **d, verdict={k: passed(v['all']) for k, v in d.items()})
    I = [i for i, x in enumerate(X) if x['track'] == 'Animal' and single[i]]; W = ('question_sound', 'question_nosound', 'reply_sound', 'reply_nosound'); ok, read = table(I, W)
    g = ci((ok['question_nosound']+ok['reply_nosound']-ok['question_sound']-ok['reply_sound'])/2); h = ci((ok['question_sound']+ok['question_nosound']-ok['reply_sound']-ok['reply_nosound'])/2)
    out['Animal'] = dict(single_right=len(I), accuracy={w: ci(ok[w]) for w in W}, unclear={w: rd(1-read[w].mean()) for w in W}, G_cost_of_the_sound=g, H_cost_of_own_words=h, interaction=ci((ok['reply_nosound']-ok['reply_sound'])-(ok['question_nosound']-ok['question_sound'])), verdict=dict(G=passed(g), H=passed(h)))
    return out
if __name__ == '__main__':
    m = sys.argv[1]; X = json.loads((HERE/'items.json').read_text(encoding='utf-8')); A = {}
    for l in open(HERE/f'{m}.jsonl', encoding='utf-8'): r = json.loads(l); A.setdefault(r['way'], {})[r['n']] = r['text']
    old = {x['file']: i for i, x in enumerate(json.loads((OLD/'items.json').read_text(encoding='utf-8')))}; V = {r['n']: r['text'] for r in map(json.loads, open(OLD/f'{m}.jsonl', encoding='utf-8')) if r['way'] == 'single'}
    single = [R.chosen(A['single'][i] if x['track'] == 'Gender' else V[old[x['file']]], x['single']) == x['single_gold'][1].lower() for i, x in enumerate(X)]   # Animal: the Single answers of v290
    o = judge(X, A, single); (HERE/f'summary_{m}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n'); print(m, json.dumps(o))
