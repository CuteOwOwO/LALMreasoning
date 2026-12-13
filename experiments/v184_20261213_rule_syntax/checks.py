"""Check the same comparisons using raw decoded letters and source-level paired changes."""
from build import ROOT,json,sha
from collections import defaultdict
from statistics import mean

def main():
    d=json.loads((ROOT/'summary.json').read_bytes())
    values=defaultdict(dict)
    for b in json.loads((ROOT/'manifest.json').read_bytes()):
        p=ROOT/'omni'/f"{b['id']:03}.json"
        assert sha(p)==d['hashes'][p.name]
        mode='sound' if b['clips'] else ('old' if b['pair']<3 else 'new')
        for j,row in zip(b['rows'],json.loads(p.read_bytes())['rows'],strict=True):
            item=b['clips'][0]['source'] if b['clips'] else j['prompt'].split('Target animal: ')[1].splitlines()[0]
            k=j.get('style',b.get('style'))
            target=j['target']
            if j['switch']:target=1-target
            label=('BA' if j['flip'] else 'AB')[target]
            values[(mode,k,item,j['order'],j['flip'])][j['switch']]=row['decoded'][1]==label
    assert len(values)==864
    for g in ['old','new','sound']:
        for k,out in d['fp'][g]['table'].items():
            z=defaultdict(int)
            for (m,v,src,o,f),r in values.items():
                if m==g and v==int(k):
                    z[src]+=int(all(r.values()))
            assert sum(z.values())==out['both']
            if int(k)==0:base=z
            change=[z[i]-base[i] for i in z]
            assert abs(mean(change)/4-out['delta'])<1e-9
            print(g,k,'sources better, tied, worse',sum(x>0 for x in change),change.count(0),sum(x<0 for x in change))

if __name__=='__main__':main()
