"""After the run: independent recount from the raw A/B scores (z), no code shared with analyze.py, plus a check for prompts that give the answer away. Usage: recount.py"""
import itertools, json, re
from pathlib import Path
H = Path(__file__).resolve().parent; src = (H/'run.py').read_text(encoding='utf-8'); ns = {}
exec(src[src.index('NAME = dict('):src.index('GRID = dict(')], ns); exec(src[src.index('def pairs('):src.index('def garble(')], ns); NAME = ns['NAME']
STYLE = ('ask1', 'ask2', 'ask3', 'other_question', 'please_listen'); print('Prompts that differ between the two sides although both words are at the same place (must be 0):')
for st in STYLE:
    bad = tot = 0
    for m in NAME:
        side = {}
        for t in NAME[m]:
            for own, other, s in ns['pairs'](m, t): x, y = (other, own) if s else (own, other); side.setdefault((x, y), set()).add(ns['prompt'](m, own, other, s, st))
        bad += sum(len(v) > 1 for v in side.values()); tot += len(side)
    print(f'  {st:15s} {bad} of {tot}')
for model in ('qwen2_audio', 'audio_flamingo3', 'omni7b', 'omni'):
    R = [json.loads(l) for l in open(H/f'{model}.jsonl', encoding='utf-8')]; S = json.loads((H/f'summary_{model}.json').read_text(encoding='utf-8')); big = 0; lines = []
    for m in NAME:
        L = list(NAME[m]); line = []
        for look in ('ask1', 'ask2', 'ask3', 'please_listen', 'play2', 'easier', 'clean', 'other_question'):
            score = {}   # (left word, right word, truth) -> list over clips of "leans to the left word", both orders averaged
            for r in R:
                if r['material'] != m or r['look'] != look: continue
                i = L.index(r['thing'])
                for j, d in enumerate((1, 7, 4)):
                    o = L[(i+d) % 8]; own = (r['z'][2*j]-r['z'][2*j+1])/2; a, b = sorted((r['thing'], o)); score.setdefault((a, b, r['thing']), []).append(own if r['thing'] == a else -own)
            v = []
            for a, b in {k[:2] for k in score}: P, Q = score[a, b, a], score[a, b, b]; v.append(sum((p > q)+.5*(p == q) for p, q in itertools.product(P, Q))/len(P)/len(Q))
            assert len(v) == 12; x = sum(v)/12; big = max(big, abs(x-S[m][look][0])); line.append(f'{look} {x:.3f}')
        lines.append(f'  {m:7s}'+'  '.join(line))
    print(model, 'largest gap to analyze.py', round(big, 5)); print('\n'.join(lines))
