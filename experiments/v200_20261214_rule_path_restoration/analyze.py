from build import ROOT, SEED, build, sha, save, json
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def main():
    run=read(ROOT/'runtime.json')
    assert run['manifest']==sha(ROOT/'manifest.json')
    assert all(sha(ROOT.parent/k)==v for k,v in run['scripts'].items())
    parent=next(ROOT.parent.glob('v199_*'))
    data=[]
    for b in build():
        p=ROOT/'omni'/f"{b['id']:03}.json"
        o=read(p)
        assert o['check']['error']<=.25 and o['check']['match']>=15
        if b['mode']=='sound':
            old=read(parent/'manifest.json')
            assert b['clips'][0]['source'] not in {x['clips'][0]['source'] for x in old if x['clips']}
        mapping={(x['switch'],x['trade'],x['first'],x['flip']):i for i,x in enumerate(b['rows'])}
        assert len(mapping)==16
        maps=np.array([[mapping[(x['switch']^(op==0),x['trade']^(op==1),x['first'],x['flip'])] for x in b['rows']] for op in (0,1)])
        assert o['check']['error']<=.25 and o['check']['match']>=15
        g=np.array([r['gold'] for r in b['rows']])
        def eval(rows):
            zs=np.asarray([r['fp'] for r in rows])
            margin=zs[np.arange(len(g)),g]-zs[np.arange(len(g)),g^1]
            hit=np.array([r['top'] for r in rows])==32+g
            return dict(margin=margin.tolist(),hit=hit.tolist(),both=(hit[maps]&hit).mean(1).tolist())
        data.append(dict(mode=b['mode'],category=b['category'],pair=b['pair'],sha=sha(p),check=o['check'],
                         scores={name:eval(rows) for name,rows in dict(native=o['clean'],mask=o['mask_clean'],**o['arms']).items()}))
    report={}
    for mode in ['text','sound']:
        r=[x for x in data if x['mode']==mode]
        pair=np.array([x['pair'] for x in r])
        rng=np.random.default_rng(SEED)
        sample=rng.integers(6,size=(5000,6))
        def estimate(x):
            vals=np.asarray([x[pair==p].mean() for p in range(6)])
            return dict(mean=vals.mean().item(),ci=np.quantile(vals[sample].mean(1),[.025,.975]).tolist())
        fl={n:np.array([x['scores'][n]['margin'] for x in r]).mean(1) for n in r[0]['scores']}
        all_items={}
        for n,z in fl.items():
            d=dict(accuracy=np.mean([x['scores'][n]['hit'] for x in r]).item(),drop=estimate(fl['mask']-z))
            d['both_assignments']=np.mean([x['scores'][n]['both'] for x in r],axis=0).tolist()
            all_items[n]=d
        restore={n:estimate(a-fl['all_closed']) for n,a in fl.items() if n.endswith('_only') or n in ('second_target','second_target_question','mask')}
        combined=fl['second_target']-np.maximum(fl['second_only'],fl['target_only'])
        all_drop=fl['mask']-fl['all_closed']
        report[mode]=dict(restored=restore,above_best_per_clip=estimate(combined),
                          fraction_of_intact=float(restore['second_target']['mean']/all_drop.mean()),arms=all_items,mask_parity_error=max(x['check']['error'] for x in r),
                          mask_same=sum(x['check']['match'] for x in r),n=16*len(r))
        print(mode,report[mode])
    save('summary.json',report)
    save('recordings.json',data)
if __name__=='__main__':main()
