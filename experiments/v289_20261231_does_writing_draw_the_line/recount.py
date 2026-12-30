"""After the run. Independent recount from the raw A/B scores (no code shared with analyze.py), and a look at what the models WROTE for each recording (post hoc, no criterion).
If both readings of a character are written as that same character, the written word cannot tell them apart; does the model still pick the right meaning?"""
import json, re
from itertools import product
from pathlib import Path
H = Path(__file__).resolve().parent; W = {w['c']: w for w in json.loads((H/'items.json').read_text(encoding='utf-8'))['words'] if w['use'] == 'test'}; Q = ['same', 'diff1', 'diff2', 'diff3']
TRAD = {'長': '长', '樂': '乐', '還': '还', '數': '数', '縫': '缝', '處': '处', '彈': '弹', '調': '调', '傳': '传', '幹': '干', '乾': '干', '隻': '只', '幾': '几', '鬥': '斗', '盡': '尽', '強': '强', '鋪': '铺', '應': '应', '興': '兴', '載': '载', '沒': '没', '惡': '恶', '會': '会', '係': '系', '參': '参', '將': '将', '纖': '纤', '觀': '观', '號': '号'}
def wins(p, n): return sum((a > b)+.5*(a == b) for a, b in product(p, n))/len(p)/len(n)
mean = lambda v: sum(v)/len(v) if v else float('nan')
for model in ('qwen2_audio', 'omni', 'omni7b', 'audio_flamingo3'):
    R = [json.loads(l) for l in open(H/f'{model}.jsonl', encoding='utf-8')]; R = [r for r in R if r['use'] == 'test']; S = json.loads((H/f'summary_{model}.json').read_text(encoding='utf-8'))['per_character']; big = 0; auc = {}
    for c in W:
        for mode in ('audio', 'typed'):
            for i, q in enumerate(Q):
                v = {k: [(r['z'][4*i]+r['z'][4*i+2]-r['z'][4*i+1]-r['z'][4*i+3])/4 for r in R if r['c'] == c and r['mode'] == mode and r['reading'] == k] for k in (1, 2)}; auc[c, mode, q] = wins(v[1], v[2]); big = max(big, abs(auc[c, mode, q]-S[c][f'{mode} {q}']))
    known = [c for c in W if min(auc[c, 'typed', q] for q in Q[:3]) >= .75]
    print(f'== {model}: largest gap to analyze.py {big:.4f}; known {len(known)}: same {mean([auc[c, "audio", "same"] for c in known]):.3f}, diff {mean([(auc[c, "audio", "diff1"]+auc[c, "audio", "diff2"])/2 for c in known]):.3f}')
    def char(t): m = re.search(r'[\u4e00-\u9fff]', t); return TRAD.get(m.group(), m.group()) if m else ''
    A = [r for r in R if r['mode'] == 'audio']; wrote = {(r['c'], r['reading'], r['speaker']): char(r['written']) for r in A}; own = {k: mean([wrote[r['c'], k, r['speaker']] == r['c'] for r in A if r['reading'] == k]) for k in (1, 2)}
    print(f'   written as the character itself: reading 1 {own[1]:.2f}, reading 2 {own[2]:.2f}')
    for name, pick in (('both written as the same character', lambda c, a, b: a == b), ('written as two different characters', lambda c, a, b: a != b)):
        pairs = [(c, s) for c in W for s in {r['speaker'] for r in A} if (c, 1, s) in wrote and (c, 2, s) in wrote and pick(c, wrote[c, 1, s], wrote[c, 2, s])]; m = {(r['c'], r['reading'], r['speaker']): r['margin'] for r in A}
        out = {q: mean([(m[c, 1, s][q] > m[c, 2, s][q])+.5*(m[c, 1, s][q] == m[c, 2, s][q]) for c, s in pairs]) for q in Q+['sound']}; print(f'   {name}: {len(pairs)} pairs from one speaker, {len({c for c, _ in pairs})} characters; right order:', {q: round(v, 2) for q, v in out.items()})
        if 'same char' in name: print('     ', ' '.join(sorted({c+'→'+wrote[c, 1, s] for c, s in pairs})))
print('\nPost hoc: plain accuracy (lean on the correct side; a fixed taste for one meaning does count here), and tone-only characters')
for model in ('qwen2_audio', 'omni', 'omni7b', 'audio_flamingo3'):
    R = [r for r in map(json.loads, open(H/f'{model}.jsonl', encoding='utf-8')) if r['use'] == 'test' and r['mode'] == 'audio']; S = json.loads((H/f'summary_{model}.json').read_text(encoding='utf-8')); hit = lambda q, k=(1, 2): mean([(r['margin'][q] > 0) == (r['reading'] == 1) for r in R if r['reading'] in k])
    print(model, {q: round(hit(q), 2) for q in Q}, 'same, reading 1 / 2:', round(hit('same', (1,)), 2), round(hit('same', (2,)), 2), '| known, tone only:', {k: S['known_tone_only'][k] for k in ('characters', 'audio same', 'audio diff', 'gap')}, '| known, merged:', {k: S['known_merged'][k] for k in ('characters', 'audio same', 'audio diff')})
import random
print('\nPost hoc: all characters split by kind of sound difference; gap = diff - same, with 95% interval over characters')
for model in ('qwen2_audio', 'omni', 'omni7b', 'audio_flamingo3'):
    S = json.loads((H/f'summary_{model}.json').read_text(encoding='utf-8'))['per_character']; rng = random.Random(289)
    for name, pick in (('only the tone differs', lambda w: w['x'][:-1] == w['y'][:-1]), ('consonant or vowel differs', lambda w: w['x'][:-1] != w['y'][:-1])):
        C = [c for c in W if pick(W[c])]; g = {m: [(S[c][f'{m} diff1']+S[c][f'{m} diff2'])/2-S[c][f'{m} same'] for c in C] for m in ('audio', 'typed')}; ci = lambda v: [round(x, 2) for x in (mean(v), *(sorted(mean(rng.choices(v, k=len(v))) for _ in range(4000))[i] for i in (100, 3900)))]
        print(f'  {model:15s} {name:27s} n={len(C)}', {f'{m} {q}': round(mean([S[c][f'{m} {q}'] for c in C]), 2) for m in ('audio', 'typed') for q in ('same', 'diff1', 'diff2')}, 'sound', round(mean([S[c]['audio sound'] for c in C]), 2), 'gap', ci(g['audio']), 'beyond typed', ci([a-b for a, b in zip(g['audio'], g['typed'])]))
