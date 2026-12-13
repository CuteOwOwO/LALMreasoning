"""Post-hoc diagnostic. Does the selected gate track both the query and the rule?"""
from collections import Counter, defaultdict
import json
from itertools import product
import sys
from analyze import HERE, MANIFEST, SMOKE, load, EXPECTED, sha, BITS


def main(stage):
    assert stage in ('smoke','full') and sha(MANIFEST)==EXPECTED
    blocks=[b for b in json.loads(MANIFEST.read_bytes())['blocks']
            if 'clips' in b and (stage=='full' or b['id'] in SMOKE)]
    cells=defaultdict(Counter)
    unique={}
    examples=[]
    for b,rows in load(blocks):
        for j,r in zip(b['jobs'],rows,strict=True):
            x,y=j['facts']
            if x==y or j['task'] not in ('direct','gate'):
                continue
            key=(b['id'],j['arm'],j['query'],x,j['target'],j['flip'],j['task'],j['inv'])
            assert key not in unique
            unique[key]=(int(r['top'].strip()=='AB'[j['gold']]), r['top'].strip(),j['gold'])
        for arm,q,x,flip in product(('name','novel','borrowed'),('sound','silence','name','borrowed','novel'),BITS,BITS):
            k=(b['id'],arm,q,x)
            group=cells[f'{arm}/{q}']
            lookup=lambda t,op,i:unique[k+(t,flip,op,i)]
            both=all(lookup(t,'direct',0)[0] for t in BITS)
            answers=[[lookup(t,'gate',i)[1] for t in BITS] for i in BITS]
            passed=all(lookup(t,'gate',i)[0] for t,i in product(BITS,repeat=2))
            group['worlds']+=1
            group['both_direct']+=both
            group['all_four_gates']+=passed
            group['both_direct_and_four_gates']+=both and passed
            group['all_valid']+=all(a in ('A','B') for row in answers for a in row)
            for i in BITS:
                group['same_letter_despite_swapping_target']+=answers[i][0]==answers[i][1]
                group['same_letter_despite_flipping_rule']+=answers[0][i]==answers[1][i]
            if q=='sound' and both:
                examples.append(dict(block=b['id'],arm=arm,first_signal=('bell','flute')[x],
                                     flip=flip,answers_rule_by_animal=answers,
                                     gold_rule_by_animal=[['AB'[lookup(t,'gate',i)[2]] for t in BITS] for i in BITS]))
    assert len(cells)==15 and all(c['worlds']==4*len(blocks) for c in cells.values())
    report=dict(manifest=EXPECTED,stage=stage,cells=cells,examples=examples)
    out=HERE/f'paired_{stage}.json'
    raw=json.dumps(report,indent=2)+'\n'
    if out.exists():
        assert out.read_text()==raw
    else:
        with out.open('x') as f:
            f.write(raw)
    for key in sorted(cells):
        if '/sound' in key or key=='name/name':
            print(key,dict(cells[key]))


if __name__=='__main__':
    main(sys.argv[1])
