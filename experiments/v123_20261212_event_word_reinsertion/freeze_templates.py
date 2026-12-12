"""Freeze reinsertion templates and standalone caption prompts."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v122_*'))))
from cohort import SOURCES, read_v121
sys.path.insert(0, str(SOURCES.parent))
from prepare import START, AUDIO, DESCRIPTIONS, sha

SENTINEL = '[EVENT_DESCRIPTION_TO_INSERT]'


def main():
    blocks = {}
    for b, items, event, t, _, _ in read_v121():
        block = blocks.setdefault(b['id'], dict(id=b['id'],pair=b['pair'], jobs=[], captions=[]))
        fields = dict(source=t['source'], event=event)
        wav = next(j['waves'][0] for j,p in items if j['mode']=='sound' and j['event']==event)
        caption = START + f'Target: {AUDIO}\nWhat is the main event in the recording? Reply with a short phrase only.\n'
        block['captions'].append(dict(**fields, waves=[wav],prefix=caption))
        hints = dict(neutral='an event in a recording', correct=DESCRIPTIONS[t['category']],
                     incorrect=DESCRIPTIONS[b['targets'][1-event]['category']], self=SENTINEL)
        for j,p in items:
            if j['task'] != 'shift' or j['mode'] != 'sound' or j['event'] != event:
                continue
            assert j['prefix'].count('\nQuestion:')==1
            for hint, note in hints.items():
                line = f'\nEvent description: The target depicts {note}.\nQuestion:'
                block['jobs'].append(dict(j, hint=hint, source=t['source'], baseline=p,
                                          prefix=j['prefix'].replace('\nQuestion:',line)))
    data = dict(seed=1231212,parent=sha(SOURCES),blocks=list(blocks.values()))
    assert sum(len(b['captions']) for b in blocks.values())==194
    assert sum(len(b['jobs']) for b in blocks.values())==6208
    with (HERE/'templates.json').open('x') as f:
        json.dump(data,f,separators=(',',':'))


if __name__ == '__main__':
    main()
