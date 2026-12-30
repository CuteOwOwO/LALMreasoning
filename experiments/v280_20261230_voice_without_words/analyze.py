"""Written before any v280 score was read. Usage: analyze.py MODEL [folder [manifest]]. Criteria are in README.md.
Separation score, .5 = no information, 1 = perfect, unaffected by a fixed liking for an answer.
voice: a man's clip gets a higher 'man' margin than a woman's clip. sentence, word: both clips of a pair face the same two options; their margins toward the truth sum to more than zero."""
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); H = Path(__file__).resolve().parent; model = sys.argv[1]; F = Path(sys.argv[2]) if len(sys.argv) > 2 else H/'scores'; rng = np.random.default_rng(280); B = 2000
I = json.loads(Path(sys.argv[3] if len(sys.argv) > 3 else H/'manifest.json').read_text())['items']; SP = sorted({i['speaker'] for i in I}); MEN = [s for s in SP if next(i for i in I if i['speaker'] == s)['man']]; WOM = [s for s in SP if s not in MEN]
R = [json.loads(l) for l in open(F/f'{model}.jsonl')]; z = {}
for r in R: z.setdefault((r['source'], r['q1'], r['q2'], r['access'], r['id']), []).append(r['margin'])
assert all(len(v) == 2 for v in z.values()); z = {k: float(np.mean(v)) for k, v in z.items()}
SAY, OFF = ['say_speaker', 'say_recording', 'say_write'], ['week', 'france']; draws = [(rng.choice(MEN, len(MEN)), rng.choice(WOM, len(WOM))) for _ in range(B)]; clips = {s: [i for i in I if i['speaker'] == s] for s in SP}; pairs = {s: sorted({i['pair'] for i in clips[s]}) for s in SP}
def table(src, q1, q2, acc):
    """voice: man-by-woman matrix of wins between speakers. content: one mean per speaker."""
    g = lambda i: z[src, q1, q2, acc, i['id']]
    if q2 == 'voice':
        a, b = np.array([[g(i) for i in clips[s]] for s in MEN]), np.array([[-g(i) for i in clips[s]] for s in WOM]); d = a[:, None, :, None]-b[None, :, None, :]; return ((d > 0)+.5*(d == 0)).mean((2, 3))
    v = lambda s: np.mean([(lambda t: (t > 0)+.5*(t == 0))(sum(g(i) for i in clips[s] if i['pair'] == p)) for p in pairs[s]]); return {s: v(s) for s in SP}
def stat(T, draw=None):
    m, w = draw if draw else (MEN, WOM)
    if isinstance(T, dict): return float(np.mean([T[s] for s in list(m)+list(w)]))
    return float(T[np.ix_([MEN.index(s) for s in m], [WOM.index(s) for s in w])].mean())
def est(f): v = [f(d) for d in draws]; return [round(float(x), 3) for x in (f(None), np.percentile(v, 2.5), np.percentile(v, 97.5))]
o = dict(model=model, clips=len(I), men=len(MEN), women=len(WOM), ab_on_top=round(float(np.mean([r['top'] for r in R])), 3))
for src in sorted({k[0] for k in z}):
    T = {(a, b, c): table(src, a, b, c) for (s, a, b, c) in {k[:4] for k in z} if s == src}; avg = lambda qs, b, c: (lambda d: float(np.mean([stat(T[a, b, c], d) for a in qs]))); p = o[src] = {}
    p['kept'] = {b: round(avg(['say_speaker', 'week'], b, 'kept')(None), 3) for b in ('voice', 'sentence', 'word')}; p['never'] = {b: round(avg(['week'], b, 'never')(None), 3) for b in p['kept']}
    p['gate'] = min(p['kept'].values()) >= .9 and max(p['never'].values()) <= .6
    Q = list(dict.fromkeys(k[1] for k in z)); p['table'] = {c: {b: {a: round(stat(T[a, b, c]), 3) for a in Q} for b in p['kept']} for c in ('cut', 'late')}
    for c in ('cut', 'late'):
        sv, ov = avg(SAY, 'voice', c), avg(OFF, 'voice', c); nos = avg(SAY[1:], 'voice', c); mk = {b: np.mean([z[src, a, b, 'kept', i['id']] for a in ('say_speaker', 'week') for i in I]) for b in ('sentence', 'word')}
        q = p[c] = dict(voice_after_asking_words=est(sv), voice_minus_unrelated=est(lambda d: sv(d)-ov(d)), voice_minus_unrelated_without_the_word_speaker=est(lambda d: nos(d)-ov(d)), sentence_after_asking_words=est(avg(SAY, 'sentence', c)), word_after_asking_words=est(avg(SAY, 'word', c)),
            content_margin_left={b: round(float(np.mean([z[src, a, b, c, i['id']] for a in SAY for i in I])/mk[b]), 3) for b in mk}, speaker_word_minus_say=est(lambda d: stat(T['speaker_word', 'voice', c], d)-sv(d)))
        q['V'] = q['voice_after_asking_words'][0] >= .75 and q['voice_minus_unrelated'][1] > 0 and q['voice_minus_unrelated_without_the_word_speaker'][1] > 0
        q['W'] = max(q['sentence_after_asking_words'][0], q['word_after_asking_words'][0]) <= .65 and max(q['content_margin_left'].values()) <= .10
        q['speaker word alone is enough'] = q['speaker_word_minus_say'][0] >= -.05
o['verdict'] = {s: dict(gate=o[s]['gate'], V=o[s]['cut']['V'], W=o[s]['cut']['W'], passed=o[s]['gate'] and o[s]['cut']['V'] and o[s]['cut']['W'], late_passed=o[s]['late']['V'] and o[s]['late']['W']) for s in ('audio', 'typed') if s in o}
print(json.dumps(o, indent=1)); (H/f'summary_{model}.json').write_text(json.dumps(o, indent=1)+'\n', encoding='utf-8', newline='\n')
