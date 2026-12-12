"""Cross two fresh sets of rule tables for each recording."""
import itertools
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v122_*'))))
from cohort import SOURCES, read_v121
sys.path.insert(0, str(SOURCES.parent))
from prepare import sha, SHIFTS

SEED = 1241212
rng = random.Random(SEED)
name_sets = [('Ben','Kate','Tony','James'), ('David','Steve','Peter','Joe')]
assignments = {}
blocks = {}
for b, items, event, t, margin, delta in read_v121():
    block = blocks.setdefault(b['id'],dict(id=b['id'],pair=b['pair'],jobs=[]))
    if b['pair'] not in assignments:
        tables = []
        for repeat in range(4):
            names = name_sets[repeat%2]
            choices = [x for x in itertools.permutations(names) if x not in tables]
            tables.append(rng.choice(choices))
        assignments[b['pair']] = tables
    for j, p in items:
        if j['task'] != 'shift' or j['mode'] != 'sound' or j['event'] != event:
            continue
        for repeat,names in enumerate(assignments[b['pair']]):
            lines = j['prefix'].splitlines()
            for e in (0,1):
                idx = 5+(e ^ j['row_order'])
                event_string = lines[idx].split(' | ')[0]
                col = j['col_order']
                lines[idx] = f'{event_string} | {names[2*e+col]} | {names[2*e+1-col]}'
            if repeat >= 2:
                lines[-1] = f"Question: Give the first name of the {SHIFTS[j['shift']]} shift handler for the target event."
            block['jobs'].append(dict(j,source=t['source'],recording=t['id'],concept=t['category'],
                                      recognition_margin=margin, recognition_delta=delta, repeat=repeat,
                                      prefix='\n'.join(lines)+'\n',labels=names,baseline=p))
data=dict(seed=SEED,parent=sha(SOURCES),blocks=list(blocks.values()))
assert sum(len(b['jobs']) for b in blocks.values())==6208
with (HERE/'manifest.json').open('x') as out:
    json.dump(data,out,separators=(',',':'))
