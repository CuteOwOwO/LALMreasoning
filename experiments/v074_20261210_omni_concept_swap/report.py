from itertools import combinations
import json
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
ANIMALS=('dog','cat','frog','bird')

def main():
    out={}
    for m in ('five_off','natural_off','permuted'):
        source=json.loads((HERE/(m+'.json')).read_text());rows=source['results']
        assert len(rows)==256
        heard={}
        for k,r in rows.items():
            a,b=r['labels'];heard[k]=a if a==b and a is not None else 'other'
        table={a:dict(Counter(heard[f'{a}_{i:02}'] for i in range(64))) for a in ANIMALS}
        pairs={}
        for a,b in combinations(ANIMALS,2):
            both=[i for i in range(64) if all(heard[f'{n}_{i:02}']==n for n in (a,b))]
            pairs[a+'/'+b]=dict(n=len(both),seeds=both)
        correct=sum(table[a].get(a,0) for a in ANIMALS)
        example=None
        joint=pairs['dog/cat']['seeds']
        if joint:
            i=joint[0];example={'index':i,'results':{a:rows[f'{a}_{i:02}'] for a in ANIMALS},
                    'weights':source['geometry'][f'dog_{i:02}']['w'],'modes':source['modes']}
        out[m]=dict(n=256,correct=correct,table=table,pairs=pairs,example=example)
    out['controls']=json.loads((HERE/'controls.json').read_text())
    (HERE/'summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
