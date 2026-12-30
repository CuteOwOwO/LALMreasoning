"""Post hoc, v274 and v275, no new model runs. After hearing an animal, does the model agree with facts that belong only to another animal?
contradiction: it says yes to its own animal and no to the other one, in both wordings, and still says yes to a fact only the other one has."""
import json, re, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; E = H.parent; rng = np.random.default_rng(2810); out = {}
V74, V75 = next(E.glob('v274_*')), next(E.glob('v275_*'))
for model, (folder, sub) in dict(omni=(V74, 'omni'), omni7b=(V75, 'omni7b'), qwen2_audio=(V75, 'qwen2_audio'), audio_flamingo3=(V75, 'audio_flamingo3')).items():
    M = json.loads((folder/'manifest.json').read_text(encoding='utf-8')); I, Q = M['inputs'], M['questions']; AN = list(M['truth'])
    Z = {x['id']: (lambda z: z[:, 0]-z[:, 1])(np.array(json.loads((folder/sub/f"{x['id']}.json").read_text())['z'])) for x in I}
    kind, prop, word = (np.array([q[k] for q in Q]) for k in ('kind', 'prop', 'wording')); tr = np.array([[bool(t) for t in M['truth'][a]] for a in AN]); count, owner = tr.sum(0), tr.argmax(0)
    fact, isa = (kind == 'fact') & (word < 2), kind == 'isa'; unique, nobody = fact & (count == 1), fact & (count == 0); baby = np.array([q['kind'] == 'fact' and q['wording'] < 2 and '"Its babies' in q['ask'] for q in Q])
    def row(x):
        z = Z[x['id']]; y = z > 0; k = AN.index(x['animal']); no = np.array([(~y[isa & (prop == e)]).all() for e in range(7)]); use = unique & (owner != k) & no[owner] & y[isa & (prop == k)].all()
        b = [z[baby & (word == w)][np.argsort(owner[baby & (word == w)])] for w in (0, 1)]
        return [y[unique & (owner == k)].mean(), y[unique & (owner != k)].mean(), y[nobody].mean(), (y & use).sum(), use.sum(), np.mean([v.argmax() == k for v in b]), np.mean([(v > 0).sum() for v in b])]
    r = out[model] = {}
    for m in ('text', 'tts', 'sound'):
        S = [x for x in I if x['mode'] == m]; an = np.array([AN.index(x['animal']) for x in S]); V = np.array([row(x) for x in S], float); f = lambda ix: V[ix, 3].sum()/V[ix, 4].sum()
        bs = [f(np.concatenate([rng.choice(np.flatnonzero(an == a), (an == a).sum()) for a in range(7)])) for _ in range(2000)]
        r[m] = dict(agrees_own_facts=V[:, 0].mean(), agrees_other_animals_facts=V[:, 1].mean(), agrees_facts_of_no_animal=V[:, 2].mean(), contradiction=[f(np.arange(len(S))), *np.percentile(bs, [2.5, 97.5])], own_baby_name_scored_highest=V[:, 5].mean(), baby_names_accepted_of_7=V[:, 6].mean())
        r[m] = {k: [round(float(q), 3) for q in v] if isinstance(v, list) else round(float(v), 3) for k, v in r[m].items()}; print(model, m, r[m])
(H/'summary_rejecting.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
