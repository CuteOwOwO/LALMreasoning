"""Post hoc. Accuracy misses information that is present but points the wrong way or is hidden by a fixed preference.
voice: AUC of the 'man' margin, men against women. words and animal: mean signed margin over its spread (d), by speaker. A fixed preference cannot raise any of these."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; rng = np.random.default_rng(1); M = {i['id']: i for i in json.loads((H/'manifest.json').read_text())['items']}; Q = ['words', 'voice', 'animal', 'listen', 'unrelated', 'everything']
SP = sorted({i['speaker'] for i in M.values()})
def auc(a, b): d = np.subtract.outer(np.array(a), np.array(b)); return float(((d > 0)+.5*(d == 0)).mean())
for m in ('omni', 'omni7b', 'qwen2_audio', 'audio_flamingo3'):
    z = {}
    for r in map(json.loads, open(H/'scores'/f'{m}.jsonl')): z.setdefault((r['q1'], r['q2'], r['access'], r['id']), []).append(r['margin'])
    z = {k: np.mean(v) for k, v in z.items()}; print('==', m)
    man = {i: 1 if M[i]['voice'][0] == 'man' else -1 for i in M}; bysp = {s: [i for i in M if M[i]['speaker'] == s] for s in SP}
    def va(q, c, sp=SP):
        g = lambda k: [z[q, 'voice', c, i]*man[i] for s in sp for i in bysp[s] if man[i] == k]; return auc(g(1), g(-1))
    row = []
    for q, c in [(q, 'cut') for q in Q]+[('listen', 'never'), ('listen', 'kept')]:
        b = []
        for _ in range(400):
            sp = rng.choice(SP, len(SP))
            if len({man[bysp[s][0]] for s in sp}) == 2: b.append(va(q, c, sp))
        row.append(f'{q}/{c} {va(q, c):.2f} [{np.percentile(b, 2.5):.2f},{np.percentile(b, 97.5):.2f}]')
    print('  voice AUC |', ' | '.join(row))
    for k in ('words', 'animal'):
        def d(q, c): v = np.array([z[q, k, c, i] for i in M]); s = np.array([np.mean([z[q, k, c, i] for i in bysp[x]]) for x in SP]); b = s[rng.integers(27, size=(2000, 27))].mean(1); return f'{q}/{c} {v.mean():+.2f} [{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}]'
        print(f'  {k} margin |', ' | '.join(d(q, c) for q, c in [(q, 'cut') for q in Q]+[('listen', 'never'), ('listen', 'kept')]))
