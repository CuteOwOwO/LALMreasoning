"""Post hoc. Draws the failures to read by hand: Single right, plain CoT wrong, 15 per model for Animal and for Gender (seed 2902). Usage: pick_failures.py TRACK"""
import random, sys
from analyze import load
from read_answers import chosen
def picked(track, k=15):
    for m in ('qwen2_audio', 'omni', 'omni7b'):
        X, A = load(m); I = [i for i, x in enumerate(X) if x['track'] == track and chosen(A['single'][i], x['single']) == x['single_gold'][1].lower() and chosen(A['cot'][i], x['multi']) != x['multi_gold'][1].lower()]
        for i in sorted(random.Random(f'2902-{m}-{track}').sample(I, k)): yield m, i, X[i], A['cot'][i]
if __name__ == '__main__':
    for m, i, x, t in picked(sys.argv[1]): t = ' '.join(t.split()); print(f"[{m} {i}] {x['label']} | {x['multi_gold']} | {t if len(t) < 620 else t[:430]+' … '+t[-180:]}")
