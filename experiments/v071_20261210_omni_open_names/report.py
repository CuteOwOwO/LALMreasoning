import json
from collections import Counter
from inference import HERE,MODES,sha,write

def main():
    result={}
    records={}
    for m in MODES:
        rows={}
        for f in (1,2,4,5):
            p=HERE/'raw'/f'{m}_{f}.json'
            rows.update({k:dict(v,fold=f) for k,v in json.loads(p.read_text()).items()})
        records[m]=rows
        out={}
        for name,folds in [('dev',(1,2)),('test',(4,5))]:
            sub=[r for r in rows.values() if r['fold'] in folds]
            yes=lambda r:r['labels']==[r['animal']]*2
            out[name]=dict(n=len(sub),ok=sum(map(yes,sub)),dog_ok=sum(yes(r) for r in sub if r['animal']=='dog'),
                    wrong_dog=sum(r['labels']==['dog','dog'] for r in sub if r['animal']!='dog'),
                    first=sum(r['labels'][0]==r['animal'] for r in sub),
                    second=sum(r['labels'][1]==r['animal'] for r in sub))
        result[m]=out
    common={}
    for k,r in records['sound'].items():
        if r['fold']>=4:
            common[k]=[m for m in MODES if records[m][k]['labels']==[r['animal']]*2]
    result.update(test_all_five=sum(len(v)==5 for v in common.values()),
                  test_dog_all_five=sum(len(v)==5 for k,v in common.items() if k.startswith('dog_')),
                  test_dog_routes={k:v for k,v in common.items() if k.startswith('dog_')},
                  blanks=json.loads((HERE/'raw/blank_0.json').read_text()),
                  hashes={p.name:sha(p) for p in sorted((HERE/'raw').glob('*.json'))})
    write(HERE/'summary.json',result)
if __name__=='__main__':main()
