"""Freeze the crossed shift-table experiment independently of model outputs."""
import itertools
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v081_*'))))
from common import DESCRIPTIONS, sha

SEED = 1211212
MODES = ('text', 'tts', 'sound')
SHIFTS = ('Day', 'Night')
NAME_SETS = [('Ben', 'David', 'Kate', 'Steve'), ('Joe', 'James', 'Tony', 'Peter')]
AUDIO = '<|audio_bos|><|AUDIO|><|audio_eos|>'
START = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'


def target_input(row, mode):
    if mode == 'text':
        return row['phrase'], []
    return AUDIO, [{'path': row['paths'][mode], 'sha': row['sha'][mode]}]


def prepare_block(block, rng):
    targets = block['targets']
    events = [DESCRIPTIONS[row['category']] for row in targets]
    names = list(NAME_SETS[block['id'] % len(NAME_SETS)])
    rng.shuffle(names)
    jobs = []
    for mode in MODES:
        for event, row in enumerate(targets):
            target, waves = target_input(row, mode)
            for reverse in (0, 1):
                first, second = events[reverse], events[1 - reverse]
                prefix = START + f'Target: {target}\nWhich event does the target depict?\nA: {first}\nB: {second}\nReply with just A or B.\n'
                jobs.append(dict(task='recognition', event=event, mode=mode, reverse=reverse, prefix=prefix,
                                 waves=waves, labels=['A', 'B'], gold=event ^ reverse))
    for row_order, col_order, shift in itertools.product((0, 1), repeat=3):
        first, second = SHIFTS[col_order], SHIFTS[1 - col_order]
        table = f'Event | {first} | {second}\n'
        for event in (row_order, 1 - row_order):
            table += f'{events[event]} | {names[2 * event + col_order]} | {names[2 * event + 1 - col_order]}\n'
        intro = START + 'The table lists who handles each event on each shift.\n' + table
        question = f'Which person handles the target event on the {SHIFTS[shift]} shift? Reply with just the first name.'
        for event, mode in itertools.chain(itertools.product((0, 1), MODES), [(0, 'silence')]):
            audios = 0
            if mode == 'silence':
                target, waves = AUDIO, []
                audios = 1
            else:
                target, waves = target_input(targets[event], mode)
            prefix = intro + f'Target: {target}\nQuestion: {question}\n'
            jobs.append(dict(task='shift', event=event, mode=mode, row_order=row_order, col_order=col_order,
                             shift=shift, prefix=prefix, waves=waves, zero_audio=audios, labels=names,
                             gold=2 * event + shift if mode != 'silence' else None))
    return dict(id=block['id'], pair=block['pair'], targets=targets, jobs=jobs)


def main():
    source = next(HERE.parent.glob('v116_*/jobs.json'))
    rng = random.Random(SEED)
    blocks = [prepare_block(block, rng) for block in json.loads(source.read_text())['blocks']]
    assert len(blocks) == 110 and len({b['pair'] for b in blocks}) == 11
    assert len({r['source'] for b in blocks for r in b['targets']}) == 220
    assert all(len(b['jobs']) == 68 for b in blocks)
    with (HERE / 'manifest.json').open('x') as out:
        json.dump(dict(seed=SEED, parent=sha(source), blocks=blocks), out, ensure_ascii=False, separators=(',', ':'))
    print(len(blocks), sum(len(b['jobs']) for b in blocks), sha(HERE / 'manifest.json'))


if __name__ == '__main__':
    main()
