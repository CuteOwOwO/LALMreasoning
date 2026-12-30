"""Written after the scores were read. Usage: posthoc.py. (1) Independent recount of the AUCs from the raw answers, without analyze.py. (2) six_same - one with intervals (named in the README as a narrowing condition, not printed by analyze.py). (3) six - one, typed against heard: exploratory, not a criterion."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; out = {}
for model in ('omni', 'omni7b', 'qwen2_audio', 'audio_flamingo3'):
    R = [json.loads(l) for l in (H/f'{model}.jsonl').open(encoding='utf-8')]; S = json.loads((H/f'summary_{model}.json').read_text(encoding='utf-8')); rng = np.random.default_rng(2852); out[model] = {}; gain = {}
    for m in ('speech', 'sound', 'typed'):
        D = {}
        for r in R:
            if r['material'] == m:
                for w, v in r['margin'].items(): D.setdefault((r['look'], r['thing'], w), {})[r['item']] = v
        W = sorted({k[1] for k in D}); P = sorted({tuple(sorted((a, b))) for _, a, b in D}); ids = {w: sorted(next(v for k, v in D.items() if k[1] == w)) for w in W}; looks = sorted({k[0] for k in D})
        def score(look, pick):
            s = []
            for a, b in P:
                p = [D[look, a, b][i] for i in pick[a]]; q = [-D[look, b, a][i] for i in pick[b]]; s.append(np.mean([(x > y)+.5*(x == y) for x in p for y in q]))
            return float(np.mean(s))
        def all_(pick): s = {k: score(k, pick) for k in looks}; s['one'] = np.mean([s[f'one{k}'] for k in range(6)]); return s
        full = all_(ids); assert all(abs(full[k]-S[m][k][0]) < 6e-4 for k in ('one', 'six', 'six_same', 'clean')), (model, m)
        boot = [all_({w: list(rng.choice(v, len(v))) for w, v in ids.items()}) for _ in range(300)]; ci = lambda f: [round(float(v), 3) for v in (f(full), *np.percentile([f(b) for b in boot], [2.5, 97.5]))]
        gain[m] = lambda b: b['six']-b['one']; gain[m+'_'] = (full, boot); out[model][m] = {'pairs': len(P), 'six_same - one': ci(lambda s: s['six_same']-s['one']), 'six - one': ci(lambda s: s['six']-s['one'])}
    g = lambda s: s['six']-s['one']
    for m in ('speech', 'sound'): f = g(gain['typed_'][0])-g(gain[m+'_'][0]); b = [g(x)-g(y) for x, y in zip(gain['typed_'][1], gain[m+'_'][1])]; out[model]['typed gain - '+m+' gain'] = [round(float(v), 3) for v in (f, *np.percentile(b, [2.5, 97.5]))]
    print(model, json.dumps(out[model]), flush=True)
(H/'posthoc.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
