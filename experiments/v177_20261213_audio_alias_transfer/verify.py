"""Independently decode labels from the frozen prompts and verify scores."""
import json
import re
import sys
from fractions import Fraction
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256

ROOT=Path(__file__).resolve().parent
raw=(ROOT/'manifest.json').read_bytes()
digest=sha256(raw).hexdigest()
children=dict(dog='puppy',cat='kitten',pig='piglet',frog='tadpole',cow='calf',sheep='lamb')


def correct(job,block):
    p=job['prompt']
    opts=re.search(r'\nA: (\w+)\. B: (\w+)\.',p).groups()
    if job['task']=='oracle':
        val=re.search(r'assigned the (\w+)\.',p)[1]
    else:
        lookup={}
        for animal,x,y in re.findall(r'The (\w+) is also called (\w+) and (\w+)\.',p):
            for k in (animal,x,y):
                lookup[k]=animal
        assert len(lookup)==6
        if job['waves']:
            val=next(c['category'] for c in block['clips'] if c['sha']==job['waves'][0]['sha'])
        else:
            val=lookup[re.search(r'Target: (\w+)\n',p)[1]]
        if job['task']=='keep':
            val=children[val]
        if job['task'] in ('direct','gate'):
            assignments={lookup[name]:s for name,s in re.findall('Signal assigned to (\\w+): ([^.]*)\\.',p)}
            assert len(assignments)==2
            val=assignments[val]
            if val=='not specified':
                return None
    if job['task'] in ('oracle','gate'):
        val=dict(re.findall(r'assigned the (\w+) must enter the (\w+) door',p))[val]
    return opts.index(val)


def main(stage):
    table=defaultdict(Counter)
    total=0
    valid=0
    checked=0
    for b in json.loads(raw)['blocks']:
        path=ROOT/'omni'/f"{b['id']:03}.json"
        pred=[]
        if stage!='design' and path.exists():
            obj=json.loads(path.read_bytes())
            assert obj['manifest']==digest and len(obj['rows'])==len(b['jobs'])
            pred=obj['rows']
        for i,j in enumerate(b['jobs']):
            y=correct(j,b)
            assert y==j['gold']
            checked+=1
            if not pred:
                continue
            r=pred[i]
            total+=1
            top=r['top'].strip()
            if top in ('A','B'):
                valid+=1
                assert max(r['logits'])==r['logits']['AB'.index(top)]
            if j['task']=='oracle':
                continue
            if j['facts'][0]==j['facts'][1]:
                continue
            key='/'.join((j['arm'],j['query'],j['task']))
            table[key].update([int(top=='AB'[y])])
    print('Decoded',checked,'gold labels from prompt. Rows scored',total,'valid',valid)
    if stage!='design':
        assert total=={'smoke':4508,'full':18008}[stage]
        result=json.loads((ROOT/f'{stage}.json').read_bytes())
        for key,c in sorted(table.items()):
            acc=float(Fraction(c[1],sum(c.values())))
            assert abs(acc-result['table'][key]['diff'])<1.e-9
            if '/sound/' in key:
                print(key,c[1],sum(c.values()))
        assert len(table)==60


if __name__=='__main__':
    main(sys.argv[1])
