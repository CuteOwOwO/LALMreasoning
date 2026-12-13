from build import ROOT,V195,SEED,LAYERS,build,sha,json,save
from collections import defaultdict
import numpy as np

def read(p):return json.loads(p.read_bytes())

def main():
    check=read(ROOT/'runtime.json')
    assert check['manifest']==sha(ROOT/'manifest.json')
    assert all(sha(ROOT.parent/k)==v for k,v in check['scripts'].items())
    blocks=build()
    assert blocks==read(ROOT/'manifest.json')
    dataset=[]
    for b in blocks:
        p=ROOT/'omni'/f"{b['id']:03}.json"
        d=read(p)
        g=np.asarray([r['gold'] for r in b['rows']])
        clean=d['clean']
        ref=read(V195/'omni'/f"{b['ref195']:03}.json")
        assert ref['clean']==clean
        def margin(rows):
            return np.array([r['fp'][v]-r['fp'][v^1] for r,v in zip(rows,g,strict=True)])
        ok=np.array([x['top'] for x in clean])==32+g
        scores={}
        for key,arms in d['layers'].items():
            assert arms['self']==clean
            for arm,xor in [('first',8),('second',4),('both',12)]:
                outputs=arms[arm]
                if key=='36_answer':assert outputs==[clean[i^xor] for i in range(len(g))]
                pred=np.array([x['top'] for x in outputs])
                eligible=ok&ok[np.arange(len(g))^xor]
                scores[key,arm]=dict(shift=(margin(clean)-margin(outputs)).tolist(),
                    n=int(eligible.sum()),follow=int((eligible&(pred==33-g)).sum()),
                    original_accuracy=np.mean(pred==32+g).item())
        dataset.append(dict(id=b['id'],mode=b['mode'],pair=b['pair'],category=b['category'],sha=sha(p),
                            base=ok.tolist(),scores={'@'.join(key):v for key,v in scores.items()}))
    result={}
    for mode in ['text','sound']:
        source=[b for b in dataset if b['mode']==mode]
        rng=np.random.default_rng(SEED)
        picks=rng.integers(6,size=(5000,6))
        pairs=np.array([r['pair'] for r in source])
        result[mode]={}
        def estimate(x):
            unit=np.asarray([x[pairs==i].mean() for i in range(6)])
            return dict(mean=unit.mean().item(),ci=np.quantile(unit[picks].mean(1),[.025,.975]).tolist())
        for key in source[0]['scores']:
            cells=[b['scores'][key] for b in source]
            a=np.array([r['shift'] for r in cells]).mean(1)
            control=np.array([b['scores'][key.split('@')[0]+'@both']['shift'] for b in source]).mean(1)
            result[mode][key]=dict(shift=estimate(a),above_both=estimate(a-control),
                 eligible=sum(r['n'] for r in cells),follow=sum(r['follow'] for r in cells),accuracy=np.mean([r['original_accuracy'] for r in cells]).item())
        print(mode,result[mode])
    save('summary.json',result)
    save('recordings.json',dataset)
if __name__=='__main__':main()
