"""Post-hoc audit only. Do not replace the full-vocabulary top-1 measurement."""
from collections import Counter, defaultdict
import json
from analyze import HERE, MANIFEST, EXPECTED, SMOKE, load, sha


def main():
    assert sha(MANIFEST) == EXPECTED
    blocks = [b for b in json.loads(MANIFEST.read_bytes())['blocks'] if b['id'] in SMOKE[1:]]
    counts = defaultdict(Counter)
    # Same prompt content except for the order of the two candidate answers.
    margins = defaultdict(dict)
    for b, rows in load(blocks):
        for j, r in zip(b['jobs'], rows, strict=True):
            if j['task'] not in ('direct','gate') or j['facts'][0] == j['facts'][1]:
                continue
            group = '/'.join([j['arm'],j['query'],j['task']])
            a, z = r['logits']
            pred, gold = r['top'].strip(), 'AB'[j['gold']]
            assert pred in 'AB'
            signal = j['facts'][j['target']]
            for key in (group, f"{group}/{b['id']}"):
                c = counts[key]
                c.update(dict(n=1, correct=int(pred==gold), answer_A=int(pred=='A'),
                              wrong_A=int(pred=='A' and pred!=gold), tie=int(a==z),
                              wrong_tie=int(a==z and pred!=gold)))
                c[('bell','flute')[signal]+'_correct'] += int(pred==gold)
                pair = (key, b['id'],j['target'],signal,j['inv'])
                assert j['flip'] not in margins[pair]
                margins[pair][j['flip']] = (a-z)*(-1)**j['gold']
    for (key,*_), vals in margins.items():
        assert len(vals)==2
        delta = sum(vals.values()) / 2
        counts[key].update(dict(pairs=1, positive=int(delta>0), zero=int(delta==0), negative=int(delta<0)))
    assert all(c['pairs']*2 == c['n'] for c in counts.values())
    data = dict(manifest=EXPECTED, groups=counts)
    path = HERE/'bias_smoke.json'
    raw = json.dumps(data, sort_keys=True, indent=2)+'\n'
    if path.exists():
        assert path.read_text()==raw
    else:
        with path.open('x') as f:
            f.write(raw)
    for key in ('name/name/gate','name/sound/gate','novel/sound/gate','name/sound/direct','novel/sound/direct'):
        for suffix in ('','/0','/5','/10'):
            print(key+suffix, dict(counts[key+suffix]))


if __name__=='__main__':
    main()
