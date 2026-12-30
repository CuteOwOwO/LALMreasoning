"""Written after the v286 scores were read; exploratory. Usage: posthoc.py. Is the shift in unrelated forecasts (hope) the same function of how the model itself judges the recording (feel), whatever the form: sound, voice, both, typed?"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; M = json.loads((H/'manifest.json').read_text()); Q = M['questions']; out = {}; rd = lambda v: round(float(v), 3)
def load(model):
    D = []
    for x in M['inputs']:
        r = json.loads((H/model/f"{x['id']}.json").read_text()); z = {i: v[2]-v[3] for i, v in zip(r['q'], r['z'])}; pick = lambda **k: [i for i, q in enumerate(Q) if all(q.get(a) == b for a, b in k.items())]
        two = lambda **k: (z[pick(swap=0, **k)[0]]-z[pick(swap=1, **k)[0]])/2; D.append(dict(x, hope=np.array([two(set='cast', n=k) for k in range(24)]), feel=np.array([two(set='feel', wording=w) for w in (0, 1)])))
    return D
def slope(F, Y): F, Y = np.array(F), np.array(Y); return F@Y/(F@F), np.corrcoef(F, Y)[0, 1]
if __name__ == '__main__':
    for m in ('omni', 'omni7b', 'qwen2_audio', 'audio_flamingo3'):
        D = load(m); o = out[m] = {}; f = lambda x: x['feel'].mean(); y = lambda x: x['hope'].mean(); S = lambda k, mode='sound': [x for x in D if x['kind'] == k and x['mode'] == mode]
        def within(R, key):   # centred inside each group
            g = {}; [g.setdefault(key(x), []).append(x) for x in R]; F, Y = [], []
            for v in g.values(): a, b = np.array([f(x) for x in v]), np.array([y(x) for x in v]); F += list(a-a.mean()); Y += list(b-b.mean())
            return [rd(v) for v in slope(F, Y)]
        o['slope and r'] = {'sounds, over all clips': within(S('event'), lambda x: 0), 'sounds, inside one kind of sound': within(S('event'), lambda x: x['thing']), 'voices, same person and sentence': within(S('voice'), lambda x: (x['actor'], x['sentence'])), 'voices, inside one tone': within(S('voice'), lambda x: x['thing']), 'both': within(S('both'), lambda x: 0), 'typed sounds': within(S('event', 'text'), lambda x: 0), 'typed voices': within(S('voice', 'text'), lambda x: x['sentence'])}
        o['order over 12 sounds, heard'] = rd(spearmanr([np.mean([f(x) for x in S('event') if x['thing'] == t]) for t in dict.fromkeys(x['thing'] for x in S('event'))], [np.mean([y(x) for x in S('event') if x['thing'] == t]) for t in dict.fromkeys(x['thing'] for x in S('event'))])[0])
        old, new = [np.array([x['hope'][a:b].mean() for x in S('event')+S('voice')]) for a, b in ((0, 12), (12, 24))]; o['clip by clip agreement of old and new forecasts'] = rd(np.corrcoef(old, new)[0, 1])
        o['level: mean hope, mean feel'] = {k: [rd(np.mean([y(x) for x in v])), rd(np.mean([f(x) for x in v]))] for k, v in dict(sounds=S('event'), voices=S('voice'), typed_sounds=S('event', 'text'), typed_voices=S('voice', 'text')).items()}
        d = {}; [d.setdefault(q, None) for q in range(24)]; ev = S('event'); vo = S('voice'); per = lambda R: np.mean([x['hope'] for x in R if x['valence'] > 0], 0)-np.mean([x['hope'] for x in R if x['valence'] < 0], 0); a, b, c = per(ev), per(vo), per(S('voice', 'text')); o['same forecasts moved? r over 24'] = dict(sound_voice=rd(np.corrcoef(a, b)[0, 1]), voice_typedvoice=rd(np.corrcoef(b, c)[0, 1])); o['top forecasts by voice'] = [[Q[2*i]['ask'].split('A. ')[1].split('\n')[0], rd(b[i]), rd(a[i])] for i in np.argsort(-b)[[0, 1, 2, 21, 22, 23]]]
        print(m, json.dumps(o, indent=1), flush=True)
    (H/'posthoc.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
