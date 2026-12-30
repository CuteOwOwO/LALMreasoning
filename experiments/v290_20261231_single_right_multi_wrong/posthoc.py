"""Post hoc, written after the answers were seen. Not part of the frozen criteria. Writes posthoc.json."""
import json
import numpy as np
from analyze import HERE, load
from read_answers import chosen, heard, options, same
MODELS = ('qwen2_audio', 'omni', 'omni7b', 'audio_flamingo3'); rng = np.random.default_rng(2903); rd = lambda v: round(float(v), 3)
def ci(v): v = np.asarray(v, float); return [rd(v.mean()), *map(rd, np.percentile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5]))]
# words in the options that point to a language
POINT = dict(Korean=('korea', 'topik', 'klat', 'kimchi', 'seoul'), French=('french', 'france', 'delf', 'dalf', 'haiti', 'paris', 'romance'), Japanese=('japan', 'jlpt', 'tokyo'), German=('german', 'goethe', 'berlin', 'indo-european'), Spanish=('spanish', 'spain', 'dele', 'siele', 'mexic', 'madrid', 'romance'), Italian=('ital', 'celi', 'cils', 'rome'), Chinese=('chin', 'hsk', 'sinitic', 'beijing', 'taiwan'), English=('english', 'ielts', 'toefl', 'pte', 'london', 'south africa', 'new zealand'))
out = {}
for m in MODELS:
    X, A = load(m); out[m] = {}
    for t in ('Animal', 'Gender', 'Emotion', 'Language'):
        I = [i for i, x in enumerate(X) if x['track'] == t and chosen(A['single'][i], x['single']) == x['single_gold'][1].lower()]; pick = {w: [chosen(A[w][i], X[i]['multi']) for i in I] for w in ('direct', 'cot', 'name_first', 'text_cot')}
        ok = {w: np.array([p == X[i]['multi_gold'][1].lower() for p, i in zip(v, I)])*1. for w, v in pick.items()}; none = np.array([pick['name_first'][k] is None or pick['cot'][k] is None for k in range(len(I))])
        right = np.array([(h := heard(A['name_first'][i], t)) is not None and same(h, X[i]['label']) for i in I]); wrong = np.array([(h := heard(A['name_first'][i], t)) is not None and not same(h, X[i]['label']) for i in I])
        r = dict(n=len(I), **{w: rd(v.mean()) for w, v in ok.items()}, name_first_minus_cot=ci(ok['name_first']-ok['cot']), text_cot_minus_name_first=ci(ok['text_cot']-ok['name_first']), readable_only=dict(n=int((~none).sum()), name_first_minus_cot=ci((ok['name_first']-ok['cot'])[~none])), says_right_name=rd(right.mean()), when_right_name=dict(n=int(right.sum()), name_first=rd(ok['name_first'][right].mean()), text_cot=rd(ok['text_cot'][right].mean())))
        if t == 'Language': W = [(X[i]['label'], heard(A['name_first'][i], t), any(p in ' '.join(options(X[i]['multi']).values()).lower() for p in POINT.get(heard(A['name_first'][i], t), ()))) for i, w in zip(I, wrong) if w]; r['wrong_language'] = dict(n=len(W), an_option_points_to_it=sum(w[2] for w in W))
        out[m][t] = r; print(m, t, json.dumps(r))
(HERE/'posthoc.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
