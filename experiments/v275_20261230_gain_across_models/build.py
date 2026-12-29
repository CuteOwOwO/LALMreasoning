"""v275 material: same facts as v274, recordings from sources v274 never used."""
import importlib.util, json, random
from pathlib import Path
HERE = Path(__file__).resolve().parent; V74 = HERE.parent/'v274_20261230_knowledge_gain'
s = importlib.util.spec_from_file_location('b74', V74/'build.py'); b = importlib.util.module_from_spec(s); s.loader.exec_module(b)
SEED = 2751230
old = json.loads((V74/'manifest.json').read_text(encoding='utf-8')); used = {x['source'] for x in old['inputs'] if 'source' in x}
rows = sorted(json.loads((b.V81/'manifest.json').read_text(encoding='utf-8')), key=lambda r: r['id'])
rng = random.Random(SEED); inp = [x for x in old['inputs'] if x['animal'] is None]
oldclips = {x['id'].split('_', 1)[1] for x in old['inputs'] if 'source' in x}
for a in b.ANIMALS:
    new, more = {}, []
    for r in rows:
        if r['category'] != a or r['id'] in oldclips: continue
        if r['source'] not in used and r['source'] not in new: new[r['source']] = r
        elif r['source'] in used: more.append(r)
    fresh = [new[s] for s in rng.sample(sorted(new), min(8, len(new)))]
    picks = [(r, False) for r in fresh] + [(r, True) for r in rng.sample(more, min(8-len(fresh), len(more)))]   # True = other clip of a source used in v274
    print(a, 'new sources', len(fresh), 'other clips of used sources', len(picks)-len(fresh))
    inp.append(dict(id=f'text_{a}', mode='text', animal=a))
    inp += [dict(id=f"sound_{r['id']}", mode='sound', animal=a, source=r['source'], reused_source=u, path=r['paths']['sound'], sha=r['sha']['sound']) for r, u in picks]
    inp += [dict(id=f"tts_{r['id']}", mode='tts', animal=a, source=r['source'], reused_source=u, path=r['paths']['tts'], sha=r['sha']['tts']) for r, u in picks[:2]]
q = [dict(x, ask=x['ask'].replace('the target event', 'the recording')) for x in old['questions']]
assert all('target event' not in x['ask'] for x in q)
p = HERE/'manifest.json'; assert not p.exists()
p.write_text(json.dumps(dict(seed=SEED, inputs=inp, questions=q, truth=old['truth']), ensure_ascii=False, indent=0)+'\n', encoding='utf-8', newline='\n')
print(len(inp), 'inputs', len(q), 'questions')
