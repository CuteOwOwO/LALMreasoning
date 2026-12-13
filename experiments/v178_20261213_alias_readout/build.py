import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
OLD = next(ROOT.parent.glob('v177_*'))
SOURCE = '27b708a206a99d762606a9c7e2e8b0287c7398cf6bfd5737b70776071cecc963'
SEED = 1781213


def sha(p):
    with open(p, 'rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1<<20), b''):
            h.update(chunk)
        return h.hexdigest()


def save(name, obj):
    p = ROOT/name
    raw = json.dumps(obj,separators=(',',':'))+'\n'
    with p.open('x') as f:
        f.write(raw)


def build():
    assert sha(OLD/'manifest.json')==SOURCE
    blocks=[]
    for b in json.loads((OLD/'manifest.json').read_bytes())['blocks']:
        if 'clips' not in b:
            continue
        rows=[]
        for idx,j in enumerate(b['jobs']):
            if j['arm'] not in ('name','novel') or j['query'] not in ('name','novel','sound'):
                continue
            if j['facts'][0]==j['facts'][1] or j['task'] not in ('gate','direct'):
                continue
            base=dict(old=idx, arm=j['arm'], query=j['query'],target=j['target'],
                      inv=j['inv'],flip=j['flip'],facts=j['facts'],waves=j['waves'])
            if j['task']=='direct':
                rows.append(dict(base, task='direct', mode='letter', rev=0, prompt=j['prompt'],answer='AB'[j['gold']]))
                continue
            prefix,tail=j['prompt'].split('Anyone',1)
            rule,question=('Anyone'+tail).split('\n',1)
            clauses=rule.removesuffix('.').split('. ')
            assert len(clauses)==2
            for ctrl in range(1+int(j['arm']==j['query']=='name')):
                signal=('bell','flute')[j['facts'][j['target']]]
                hint=f'The target has been assigned the {signal}.\n' if ctrl else ''
                for rev in (0,1):
                    p=prefix+hint+'. '.join(clauses[::1-2*rev])+'.\n'
                    opts=re.findall(r'[AB]: (\w+)\.',question)
                    for mode in ('letter','word'):
                        q=question if mode=='letter' else question.split('\n')[0]+f'\nReply with just {opts[0]} or {opts[1]}.\n'
                        ans=('AB' if mode=='letter' else opts)[j['gold']]
                        if not ctrl and not rev and mode=='letter':
                            assert p+q==j['prompt']
                        rows.append(dict(base,task='hint' if ctrl else 'gate',rev=rev,mode=mode,prompt=p+q,answer=ans))
        assert len(rows)==496
        blocks.append(dict(id=b['id'],clips=b['clips'],rows=rows))
    assert len(blocks)==12
    return blocks


if __name__=='__main__':
    blocks=build()
    if sys.argv[1]=='prepare':
        save('manifest.json',blocks)
    assert json.loads((ROOT/'manifest.json').read_bytes())==blocks
    print(sha(ROOT/'manifest.json'),sum(len(b['rows']) for b in blocks))
