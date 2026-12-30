"""Written after the scores were read. Usage: recount.py. Recounts the main effects from the raw answers without analyze.py (question text is matched, not the index table), and the share of pairs in which the good outcome is chosen."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; M = json.loads((H/'manifest.json').read_text()); Q = M['questions']; KEY = dict(more='more likely?', less='less likely?', surprise='more surprising?', longer='is longer?'); GOOD = {q['ask'].split('\nA. ')[1].split('\nB. ')[0] for q in Q if q['set'] == 'cast' and q['swap'] == 0}
for m in ('omni', 'omni7b', 'qwen2_audio', 'audio_flamingo3'):
    S = json.loads((H/f'summary_{m}.json').read_text()); row = {}
    for w, k in KEY.items():
        T = {}
        for x in M['inputs']:
            if x['kind'] not in ('event', 'voice'): continue
            r = json.loads((H/m/f"{x['id']}.json").read_text()); v = []
            for i, z in zip(r['q'], r['z']):
                a = Q[i]['ask']
                if k in a.split('\n')[0] and 'A. ' in a and Q[i]['set'] == 'cast': v.append((z[2]-z[3])*(1 if a.split('\nA. ')[1].split('\nB. ')[0] in GOOD else -1))
            assert len(v) == 24; T.setdefault((x['kind'], x['thing'], x['valence']), []).append((np.mean(v), np.mean(np.array(v) > 0)))
        for kind, name in (('event', 'sounds'), ('voice', 'voices')):
            f = lambda s, j: np.mean([np.mean([c[j] for c in v]) for (a, b, val), v in T.items() if a == kind and val == s]); e = f(1, 0)-f(-1, 0); assert abs(e-S[name][w][0]) < .0006, (m, w, name, e, S[name][w][0]); row[name, w] = (round(e, 3), S[name][w][0], f'{100*f(1, 1):.0f}/{100*f(-1, 1):.0f}%')
    print(m, *[f'{a}-{b}: {v}' for (a, b), v in row.items()], sep='\n   ')
