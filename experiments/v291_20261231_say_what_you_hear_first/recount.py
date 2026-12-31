"""Second reading of the letters, other code than analyze.py; also accepts "b" in quotes and a letter after 'option', which the frozen rule misses. Prints and writes recount.json."""
import json, re
import numpy as np
from posthoc import HERE, MODELS, W, data, says
rng = np.random.default_rng(2912); rd = lambda v: round(float(v), 3)
def letter(t, q):
    t = t.replace('*', ''); parts = re.split(r'\(([a-h])\)', q); O = {parts[k]: parts[k+1].strip().rstrip('.').lower() for k in range(1, len(parts)-1, 2)}
    v = re.findall(r'''answer(?:\s+(?:is|would be|should be))?\s*[:=]?\s*(?:option\s*)?["'“‘(]*\s*([a-hA-H])(?=["'”’).,:;\s]|$)(?!\s+(?:kilt|male|female|man|woman|baritone|soprano|tenor|bass|[a-z]{4,}))''', t, re.I) or re.findall(r'\(\s*([a-hA-H])\s*\)', re.split(r'(?<=[.!?])\s', t)[-1]) or re.findall(r'^\W*([a-hA-H])\W*$', t)
    if v and v[-1].lower() in O: return v[-1].lower()
    for part in (re.split(r'answer\s*(?:is)?\s*[:=]?', t, flags=re.I)[-1], t):
        hit = [k for k, o in O.items() if o and re.search(r'(^|\W)'+re.escape(o)+r'(\W|$)', part.lower())]; hit = [k for k in hit if not any(O[k] != O[j] and O[k] in O[j] for j in hit)]
        if len(hit) == 1: return hit[0]
def ci(v): v = np.asarray(v, float); return [rd(v.mean()), *map(rd, np.percentile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5]))]
if __name__ == '__main__':
    out = {}
    for m in MODELS:
        X, A, single = data(m); S = json.loads((HERE/f'summary_{m}.json').read_text()); o = out[m] = {}
        I = [i for i, x in enumerate(X) if x['track'] == 'Gender' and single[i]]; p = {w: [letter(A[w][i], X[i]['multi']) for i in I] for w in W}; ok = {w: np.array([a == X[i]['multi_gold'][1].lower() for a, i in zip(p[w], I)])*1. for w in W}
        o['gender'] = {w: rd(ok[w].mean()) for w in W}; o['unclear'] = {w: rd(np.mean([a is None for a in p[w]])) for w in W}; o.update(D=ci(ok['name_first']-ok['cot']), E=ci(ok['name_first']-ok['count_first']), F=ci(ok['name_first']-ok['words_first']))
        s = {w: np.array([{None: 'never', X[i]['label']: 'right'}.get(says(A[w][i]), 'wrong') for i in I]) for w in W}; o['correct_by_what_it_says'] = {w: {k: [int((s[w] == k).sum()), rd(ok[w][s[w] == k].mean()) if (s[w] == k).any() else None] for k in ('right', 'wrong', 'never')} for w in W}; f = ok['cot'] == 0; o['cot_failures'] = dict(n=int(f.sum()), **{k: rd((s['cot'][f] == k).mean()) for k in ('right', 'wrong', 'never')})
        J = [i for i, x in enumerate(X) if x['track'] == 'Animal' and single[i]]; C = ('question_sound', 'question_nosound', 'reply_sound', 'reply_nosound'); p = {w: [letter(A[w][i], X[i]['multi']) for i in J] for w in C}; q = {w: np.array([a == X[i]['multi_gold'][1].lower() for a, i in zip(p[w], J)])*1. for w in C}
        o['animal'] = {w: rd(v.mean()) for w, v in q.items()}; o['animal_unclear'] = {w: rd(np.mean([a is None for a in v])) for w, v in p.items()}; o['G'] = ci((q['question_nosound']+q['reply_nosound']-q['question_sound']-q['reply_sound'])/2); o['H'] = ci((q['question_sound']+q['question_nosound']-q['reply_sound']-q['reply_nosound'])/2)
        d = [abs(o['gender'][w]-S['Gender']['accuracy'][w][0]) for w in W]+[abs(o['animal'][w]-S['Animal']['accuracy'][w][0]) for w in C]; print(m, json.dumps(o), '\n   largest difference from the frozen reading', rd(max(d)))
    (HERE/'recount.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
