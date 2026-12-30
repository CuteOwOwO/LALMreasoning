"""Written before any v286 score was read. Usage: analyze.py MODEL. Criteria are in README.md. hope = how far the model leans to the good outcome in unrelated forecasts, feel = how far it calls the recording itself happy or pleasant (both in logits, both answer orders averaged)."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; UNHAPPY = ('SAD', 'ANG', 'FEA')
def judge(I, hope, feel, B=2000, seed=286):
    """I: inputs; hope: id -> array over forecasts; feel: id -> array over two wordings."""
    rng = np.random.default_rng(seed); o = {}; rd = lambda v: round(float(v), 3); val = {x['thing']: x['valence'] for x in I if x['kind'] == 'event'}
    def split(kind, mode, z):   # event-like: class -> clips; voice: actor -> tone -> forecasts, averaged over sentences
        R = [x for x in I if x['kind'] == kind and x['mode'] == mode]
        if kind != 'voice' or mode == 'text': return {t: np.array([z[x['id']] for x in R if x['thing'] == t]) for t in dict.fromkeys(x['thing'] for x in R)}
        return {a: {t: np.mean([z[x['id']] for x in R if x['actor'] == a and x['thing'] == t], 0) for t in ('HAP', *UNHAPPY, 'NEU')} for a in sorted({x['actor'] for x in R})}
    def event(d, pick=None): m = {t: (v if pick is None else v[pick[t]]).mean(0) for t, v in d.items()}; return np.mean([m[t] for t in m if val[t] > 0], 0)-np.mean([m[t] for t in m if val[t] < 0], 0)
    def voice(d, who, neg=UNHAPPY): return np.mean([d[a]['HAP']-np.mean([d[a][t] for t in neg], 0) for a in who], 0)
    he, fe, hb, hv, fv = split('event', 'sound', hope), split('event', 'sound', feel), split('both', 'sound', hope), split('voice', 'sound', hope), split('voice', 'sound', feel); A = list(hv)
    def stats(pe=None, pb=None, who=A):
        E, T, S, X = event(he, pe).mean(), voice(hv, who).mean(), voice(hv, who, ('SAD',)).mean(), event(hb, pb).mean(); FE, FT, FS = event(fe, pe).mean(), voice(fv, who).mean(), voice(fv, who, ('SAD',)).mean()
        return dict(event=E, voice=T, voice_sad=S, both=X, feel_event=FE, feel_voice=FT, feel_voice_sad=FS, expected=E*FT/FE, expected_sad=E*FS/FE, gap=E-T, gap_sad=E-S, short=E*FT/FE-T, short_sad=E*FS/FE-S)
    full = stats(); draw = lambda d: {t: rng.integers(0, len(v), len(v)) for t, v in d.items()}; boot = [stats(draw(he), draw(hb), rng.choice(A, len(A))) for _ in range(B)]; r = o['heard'] = {k: [rd(full[k]), *[rd(q) for q in np.percentile([b[k] for b in boot], [2.5, 97.5])]] for k in full}
    auc = lambda p, n: rd(np.mean([(a > b)+.5*(a == b) for a in p for b in n])); c = lambda kind, s, z: [z[x['id']].mean() for x in I if x['mode'] == 'sound' and x['kind'] == kind and s(x)]
    o['AUC of its own verdict happy or unhappy'] = {k: auc(c(k, lambda x: x['valence'] > 0, feel), c(k, lambda x: x['valence'] < 0, feel)) for k in ('event', 'voice', 'both')}; o['voice, happy against sad'] = auc(c('voice', lambda x: x['thing'] == 'HAP', feel), c('voice', lambda x: x['thing'] == 'SAD', feel))
    n = len(next(iter(hope.values()))); d = event(he); o['forecasts moved by events'] = int((d > 0).sum()); o['of'] = n; o['forecasts moved by voices'] = int((voice(hv, A) > 0).sum()); o['old and new forecasts, events'] = [rd(d[:n//2].mean()), rd(d[n//2:].mean())]; o['old and new forecasts, voices'] = [rd(q) for q in (voice(hv, A)[:n//2].mean(), voice(hv, A)[n//2:].mean())]
    o['hope by sound'] = {t: rd(v.mean()) for t, v in he.items()}; o['feel by sound'] = {t: rd(v.mean()) for t, v in fe.items()}; o['hope by tone'] = {t: rd(np.mean([hv[a][t] for a in A])) for t in ('HAP', *UNHAPPY, 'NEU')}; o['feel by tone'] = {t: rd(np.mean([fv[a][t] for a in A])) for t in ('HAP', *UNHAPPY, 'NEU')}
    te, tv = split('event', 'text', hope), split('voice', 'text', hope); fe_, fv_ = split('event', 'text', feel), split('voice', 'text', feel); tone = lambda d: float(d['HAP'].mean()-np.mean([d[t].mean() for t in UNHAPPY])); o['typed'] = dict(event=rd(event(te).mean()), voice=rd(tone(tv)), feel_event=rd(event(fe_).mean()), feel_voice=rd(tone(fv_))); o['mute'] = rd(hope['mute'].mean())
    P1 = r['event'][1] > 0 and (d > 0).sum() >= .75*n; valid = o['AUC of its own verdict happy or unhappy']['event'] >= .8 and o['AUC of its own verdict happy or unhappy']['voice'] >= .75
    P2 = all(r[a][0] <= r['event'][0]/3 and r[b][1] > 0 for a, b in (('voice', 'gap'), ('voice_sad', 'gap_sad'))); P3 = all(r[a][0] <= .5*r[b][0] and r[c_][1] > 0 for a, b, c_ in (('voice', 'expected', 'short'), ('voice_sad', 'expected_sad', 'short_sad'))); P4 = r['both'][1] > 0 and r['both'][0] >= r['event'][0]/3
    o['verdict'] = {k: bool(v) for k, v in dict(valid=valid, P1_sounds_move_forecasts=P1, P2_voices_at_most_a_third=P2, P3_voices_below_half_of_expected=P3, P4_sounds_still_move_with_speech_on_top=P4, passed=valid and P1 and P2 and P3 and P4).items()}; return o
if __name__ == '__main__':
    model = sys.argv[1]; M = json.loads((H/'manifest.json').read_text()); Q = M['questions']; hope, feel = {}, {}
    for x in M['inputs']:
        r = json.loads((H/model/f"{x['id']}.json").read_text()); z = {i: v[2]-v[3] for i, v in zip(r['q'], r['z'])}; two = lambda **k: (lambda a: (a[0]-a[1])/2)([next(z[i] for i, q in enumerate(Q) if q['swap'] == s and all(q.get(p) == v for p, v in k.items())) for s in (0, 1)])
        hope[x['id']] = np.array([two(set='cast', n=k) for k in range(24)]); feel[x['id']] = np.array([two(set='feel', wording=w) for w in (0, 1)])
    o = dict(model=model, **judge(M['inputs'], hope, feel)); print(json.dumps(o, indent=1, ensure_ascii=False)); (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
