"""Post hoc, written after the v291 answers were seen. (1) Does the reply state the speaker's gender, by a sentence rule? (2) Animal comparisons on answers readable in all four cells. Writes posthoc.json. `posthoc.py read` prints random rows to check rule (1) by hand."""
import json, random, re, sys
from collections import Counter
import numpy as np
from analyze import HERE, OLD, R, chosen
MODELS = ('qwen2_audio', 'omni', 'omni7b', 'audio_flamingo3'); W = ('cot', 'name_first', 'count_first', 'words_first'); rng = np.random.default_rng(2911); rd = lambda v: round(float(v), 3)
def ci(v): v = np.asarray(v, float); return [rd(v.mean()), *map(rd, np.percentile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5]))]
F, M = r'(?:female|woman|girl|lady)', r'(?:male|man|boy|gentleman)'
SAY = re.compile(r"\b(?:speaker|voice|person speaking|individual|audio|recording|gender|speech)\b(?:(?!\b(?:same gender|option|if|whether|or)\b)[^.;\n]){0,70}?\b(?:is|was|as|be|sounds?|of|by|a)\s+(?:\w+\s+){0,3}?(?P<g>"+F+'|'+M+r')\b(?!\s*(?:or|/|and)\b)', re.I)
def says(t):
    """Gender the reply gives to the speaker, or None. Conditional sentences are skipped."""
    t = t.replace('**', '')
    if m := re.match(r'\W*(female|male|woman|man)\b\W', t+' ', re.I): return 'female' if re.fullmatch(F, m[1], re.I) else 'male'
    for m in SAY.finditer(t):
        a = t[max(0, t.rfind('.', 0, m.start())):m.start()]
        if re.search(r'\b(?:if|whether|assum\w+|identify|determine)\b', a+m[0], re.I): continue
        return 'female' if re.fullmatch(F, m['g'], re.I) else 'male'
def data(m):
    X = json.loads((HERE/'items.json').read_text(encoding='utf-8')); A = {}
    for l in open(HERE/f'{m}.jsonl', encoding='utf-8'): r = json.loads(l); A.setdefault(r['way'], {})[r['n']] = r['text']
    old = {x['file']: i for i, x in enumerate(json.loads((OLD/'items.json').read_text(encoding='utf-8')))}; V = {r['n']: r['text'] for r in map(json.loads, open(OLD/f'{m}.jsonl', encoding='utf-8')) if r['way'] == 'single'}
    ok = [R.chosen(A['single'][i] if x['track'] == 'Gender' else V[old[x['file']]], x['single']) == x['single_gold'][1].lower() for i, x in enumerate(X)]; return X, A, ok
if __name__ == '__main__':
    out = {}
    for m in MODELS:
        X, A, single = data(m); I = [i for i, x in enumerate(X) if x['track'] == 'Gender' and single[i]]; o = out[m] = {}
        if 'read' in sys.argv:
            for w in W:
                for i in random.Random(f'{m}{w}').sample(I, 4): t = ' '.join(A[w][i].split()); print(f"{m} {w} {i} {X[i]['label']} rule={says(A[w][i])} pick={chosen(A[w][i], X[i]['multi'])} gold={X[i]['multi_gold']} | {t if len(t) < 420 else t[:300]+' … '+t[-110:]}")
            continue
        for w in W:
            s = np.array([{None: 'never', X[i]['label']: 'right'}.get(says(A[w][i]), 'wrong') for i in I]); c = np.array([chosen(A[w][i], X[i]['multi']) == X[i]['multi_gold'][1].lower() for i in I]); o[w] = {k: dict(share=rd((s == k).mean()), n=int((s == k).sum()), correct=rd(c[s == k].mean()) if (s == k).any() else None) for k in ('right', 'wrong', 'never')}
            print(m, w, o[w])
        J = [i for i, x in enumerate(X) if x['track'] == 'Animal' and single[i]]; C = ('question_sound', 'question_nosound', 'reply_sound', 'reply_nosound'); p = {w: [chosen(A[w][i], X[i]['multi']) for i in J] for w in C}; k = np.array([all(p[w][n] is not None for w in C) for n in range(len(J))]); q = {w: np.array([a == X[i]['multi_gold'][1].lower() for a, i in zip(p[w], J)])[k]*1. for w in C}
        o['animal_readable_in_all_four'] = dict(n=int(k.sum()), accuracy={w: rd(v.mean()) for w, v in q.items()}, G=ci((q['question_nosound']+q['reply_nosound']-q['question_sound']-q['reply_sound'])/2), H=ci((q['question_sound']+q['question_nosound']-q['reply_sound']-q['reply_nosound'])/2)); print(m, o['animal_readable_in_all_four'])
        G = {w: np.array([chosen(A[w][i], X[i]['multi']) == X[i]['multi_gold'][1].lower() for i in I])*1. for w in W}; o['gender_minus_cot'] = {w: ci(G[w]-G['cot']) for w in W[1:]}; print(m, 'minus cot', o['gender_minus_cot'])
    if 'read' not in sys.argv: (HERE/'posthoc.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
