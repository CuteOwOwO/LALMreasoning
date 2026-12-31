"""Post hoc. Does the reply follow he/she in the spoken words instead of the voice? The words are taken from Omni-7B's own transcripts (words_first), so they are not checked by a person. Writes pronouns.json."""
import json, re
import numpy as np
from posthoc import HERE, MODELS, R, chosen, data, says
rd = lambda v: round(float(v), 3); X, T, _ = data('omni7b'); kind = {}
for i, x in enumerate(X):
    if x['track'] != 'Gender': continue
    t = re.split(r'\n|Step 1', T['words_first'][i])[0]; q = re.search(r'["“\'‘](.+)["”\'’]', t); t = (q[1] if q else t).lower(); m, f = bool(re.search(r'\b(he|his|him|himself)\b', t)), bool(re.search(r'\b(she|her|hers|herself)\b', t)); kind[i] = 'none' if not (m or f) else 'both' if m and f else ('same' if ('male' if m else 'female') == x['label'] else 'opposite')
print({k: sum(v == k for v in kind.values()) for k in ('same', 'opposite', 'none', 'both')}); out = dict(items={k: sum(v == k for v in kind.values()) for k in ('same', 'opposite', 'none', 'both')})
for m in MODELS:
    X, A, single = data(m); o = out[m] = {}
    o['single'] = {k: [n := sum(v == k for v in kind.values()), rd(np.mean([single[i] for i, v in kind.items() if v == k]))] for k in ('same', 'opposite', 'none')}
    for w in ('cot', 'name_first', 'count_first', 'words_first'):
        o[w] = {}
        for k in ('same', 'opposite', 'none'):
            I = [i for i, v in kind.items() if v == k and single[i]]; s = [says(A[w][i]) for i in I]; o[w][k] = dict(n=len(I), correct=rd(np.mean([chosen(A[w][i], X[i]['multi']) == X[i]['multi_gold'][1].lower() for i in I])), says_wrong_gender=rd(np.mean([g is not None and g != X[i]['label'] for g, i in zip(s, I)])), points_to_a_pronoun=rd(np.mean([bool(re.search(r'pronoun|(?:use|uses|using|word|term|terms|phrase|mention|says)\b[^.]{0,30}["\'“‘](?:he|she|his|her|him)\b', A[w][i], re.I)) for i in I])))
    print(m, 'single', o['single']); [print('   ', w, {k: (v['n'], v['correct'], v['says_wrong_gender'], v['points_to_a_pronoun']) for k, v in o[w].items()}) for w in ('cot', 'name_first', 'count_first', 'words_first')]
# separates following the pronoun from a general lean towards answering male
pro = lambda i: 'none' if kind[i] == 'none' else 'he' if (kind[i] == 'same') == (X[i]['label'] == 'male') else 'she'
for m in MODELS:
    X, A, _ = data(m); o = out[m]['share_male_by_voice_and_pronoun'] = {}; ms = lambda i: R.chosen(A['single'][i], X[i]['single']) == next(l for l, v in R.options(X[i]['single']).items() if v.strip().lower() == 'male')
    for l in ('male', 'female'):
        for q in ('he', 'she', 'none'): I = [i for i in kind if X[i]['label'] == l and pro(i) == q]; J = [i for i in I if says(A['words_first'][i])]; o[f'voice {l}, words {q}'] = dict(n=len(I), single=rd(np.mean([ms(i) for i in I])), after_writing_words=[len(J), rd(np.mean([says(A['words_first'][i]) == 'male' for i in J])) if J else None])
    print(m, json.dumps(o))
(HERE/'pronouns.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
