"""Post hoc. v279 judged voice by separation and sentences by accuracy. Put both on both measures, in v279 and v280 (audio, cut)."""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf-8'); E = Path(__file__).resolve().parent.parent; rng = np.random.default_rng(281); M = ['omni', 'omni7b', 'qwen2_audio', 'audio_flamingo3']; out = {}
v9, v0 = next(E.glob('v279_*')), next(E.glob('v280_*'))
def load(f, src=None):
    z = collections.defaultdict(list)
    for l in open(f):
        r = json.loads(l)
        if src is None or r['source'] == src: z[r['q1'], r['q2'], r['access'], r['id']].append(r['margin'])
    return {k: (np.mean(v), np.mean([(x > 0)+.5*(x == 0) for x in v])) for k, v in z.items()}
def auc(a, b): d = np.subtract.outer(a, b); return ((d > 0)+.5*(d == 0)).mean()
def pairs(z, q1, q2, groups, spk):    # separation inside matched pairs, with a speaker bootstrap
    s = collections.defaultdict(list)
    for g, ids in groups.items(): t = sum(z[q1, q2, 'cut', i][0] for i in ids); s[spk[ids[0]]].append((t > 0)+.5*(t == 0))
    v = np.array([np.mean(x) for x in s.values()]); b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); return [round(float(x), 2) for x in (v.mean(), *np.percentile(b, [2.5, 97.5]))]
I9 = json.loads((v9/'manifest.json').read_text(encoding='utf-8'))['items']; I0 = json.loads((v0/'manifest.json').read_text(encoding='utf-8'))['items']
g9, g0 = collections.defaultdict(list), collections.defaultdict(list)
for i in I9:    # two clips of one speaker that face the same two sentences in opposite roles
    for j in I9:
        if i['id'] < j['id'] and i['speaker'] == j['speaker'] and i['words'] == j['words'][::-1]: g9[i['id'], j['id']] = [i['id'], j['id']]
for i in I0: g0[i['pair']].append(i['id'])
assert all(len(v) == 2 for v in g0.values())
s9, s0 = {i['id']: i['speaker'] for i in I9}, {i['id']: i['speaker'] for i in I0}; print('v279 matched pairs', len(g9), 'of', len(I9), 'clips; v280', len(g0))
for m in M:
    a, b = load(v9/'scores'/f'{m}.jsonl'), load(v0/'scores'/f'{m}.jsonl', 'audio'); o = out[m] = {}
    q9 = sorted({k[0] for k in a}); man9 = {i['id']: i['voice'][0] == 'man' for i in I9}; man0 = {i['id']: bool(i['man']) for i in I0}
    for name, z, q1, vq, sq, man, g, s in (('v279', a, 'words', 'voice', 'words', man9, g9, s9), ('v280', b, 'say_speaker', 'voice', 'sentence', man0, g0, s0)):
        sg = {i: z[q1, vq, 'cut', i][0]*(1 if man[i] else -1) for i in man}
        o[name] = dict(voice_separation=round(float(auc([sg[i] for i in man if man[i]], [sg[i] for i in man if not man[i]])), 2), voice_accuracy=round(float(np.mean([z[q1, vq, 'cut', i][1] for i in man])), 2), sentence_separation=pairs(z, q1, sq, g, s), sentence_accuracy=round(float(np.mean([z[q1, sq, 'cut', i][1] for i in man])), 2))
    print(m, json.dumps(o))
(v0/'summary_metrics.json').write_text(json.dumps(out, indent=1)+'\n', encoding='utf-8', newline='\n')
