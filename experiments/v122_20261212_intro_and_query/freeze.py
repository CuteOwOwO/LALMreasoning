import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V121 = next(HERE.parent.glob('v121_*'))
sys.path.insert(0, str(V121))
from prepare import DESCRIPTIONS, MODES, START, sha, target_input

ORIGINAL = 'Assign each target to the same reviewer as the example of the same event category. Use only the current assignments.'
NEUTRAL = 'The table gives the current reviewer assignments for the two event categories. Use only the current assignments.'
QUESTIONS = (
    "Which reviewer is assigned to the target? Reply with just the reviewer's first name.",
    "Which reviewer is assigned to the example of a different category from the target? Reply with just the reviewer's first name.",
)


def main():
    parent = V121 / 'manifest.json'
    blocks = json.loads(parent.read_text())['blocks']
    for b in blocks:
        targets = b['targets']
        labels = b['jobs'][12]['labels'][::2]
        events = [DESCRIPTIONS[t['category']] for t in targets]
        b['jobs'] = [j for j in b['jobs'] if j['task'] == 'recognition']
        for r, i, q in itertools.product(range(2), repeat=3):
            intro = (ORIGINAL, NEUTRAL)[i]
            table = ''.join(f'Example {n+1}: {events[e]}\nReviewer: {labels[e]}\n'
                            for n,e in enumerate((r,1-r)))
            for e, mode in itertools.product(range(2), MODES):
                target, waves = target_input(targets[e], mode)
                prefix = START + intro + '\n' + table + f'Target: {target}\nQuestion: {QUESTIONS[q]}\n'
                b['jobs'].append(dict(task='query', row=r, intro=i, query=q, event=e, mode=mode,
                                      prefix=prefix, waves=waves, labels=labels, gold=e^q))
        assert len(b['jobs']) == 60
    with (HERE/'manifest.json').open('x') as out:
        json.dump(dict(seed=1221212,parent=sha(parent),blocks=blocks),out,separators=(',',':'))
    print(len(blocks),sha(HERE/'manifest.json'))


if __name__ == '__main__':
    main()
