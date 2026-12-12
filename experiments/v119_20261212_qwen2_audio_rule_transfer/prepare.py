import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
original = 'Assign each target to the same reviewer as the example of the same event category. Use only the current assignments.'
neutral = 'The table gives the current reviewer assignments for the two event categories. Use only the current assignments.'
jobs = []
parents = {}
for version, task in [(97,'recognize'), (98,'direct'), (99,'direct'), (100,'direct'), (109,'options'), (112,'other')]:
    path = next(here.parent.glob(f'v{version:03}_*/jobs.json'))
    parents[str(version)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for block in json.loads(path.read_text())['blocks']:
        if block['split'] != 'new':
            continue
        for index, parent in enumerate(block['jobs']):
            if parent['inv'] or parent['question_route'] not in ('text','slt'):
                continue
            target = block['targets'][parent['t']]
            modes = [parent['target']]
            if task in ('other','options') and parent['target'] == 'sound':
                modes.append('tts')
            for mode in modes:
                for intro in (['original', 'neutral'] if task in ('direct','other') else ['original']):
                    job = dict(parent)
                    if mode != parent['target']:
                        job['waves'] = [dict(path=target['paths']['tts'], sha=target['sha']['tts'], mode='sound'), *parent['waves'][1:]]
                    assert job['prefix'].count(original) == 1
                    if intro == 'neutral':
                        job['prefix'] = job['prefix'].replace(original, neutral)
                    jobs.append(dict(job, target=mode, source=target['source'], pair=block['pair'], task=task, intro=intro,
                                     parent=[version, block['id'], index]))
assert len({j['source'] for j in jobs}) == 22
with (here/'jobs.json').open('x') as out:
    json.dump(dict(parents=parents,jobs=jobs),out,ensure_ascii=False)
print(len(jobs))
