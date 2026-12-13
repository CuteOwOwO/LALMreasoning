from build import ROOT,V193,SEED,LAYERS,build,sha,json,save
from collections import defaultdict
import numpy as np

def read(p):return json.loads(p.read_bytes())

def main():
    rows=[]
    report={}
    bdata=build()
    assert bdata==read(ROOT/'manifest.json')
    check=read(ROOT/'runtime.json')
    assert check['manifest']==sha(ROOT/'manifest.json')
    assert all(sha(ROOT.parent/k)==v for k,v in check['scripts'].items())
    for b in bdata:
        p=ROOT/'omni'/f"{b['id']:03}.json"
        result=read(p)
        ref=read(V193/f"omni{b['reference']%2}"/f"{b['reference']:03}.json")['rows']
        base=result['clean']
        gold=np.array([r['gold'] for r in b['rows']])
        def margin(arr):
            return np.array([r['fp'][v]-r['fp'][1-v] for r,v in zip(arr,gold,strict=True)])
        def top(arr):
            a=np.array([r['top'] for r in arr])
            assert a.shape==(16,)
            return a
        base_hit=top(base)==32+gold
        base_enter=dict(mode=b['mode'],category=b['category'],source=b['clips'][0]['source'] if b['clips'] else b['category'],
                        fp_margin=margin(base).tolist(),hit=base_hit.tolist(),sha=sha(p),arm={},
                        replay=[dict(top=s['top']==ref[r['ref']]['top'][1],
                                     max_delta=max(abs(a-bv) for a,bv in zip(s['fp'],ref[r['ref']]['fp'])))
                                     for r,s in zip(b['rows'],base,strict=True)])
        assert set(result['layers'])==set(map(str,LAYERS))
        for layer,a in result['layers'].items():
            assert a['self']==base
            stats={}
            for name,items in a.items():
                outputs=top(items)
                donor_xor={'first':8,'second':4,'both':12}.get(name,0)
                joint=base_hit&base_hit[np.arange(16)^donor_xor]
                stats[name]=dict(shift=(margin(base)-margin(items)).tolist(),
                                 counter=((outputs==33-gold)&base_hit).tolist(),
                                 clean_donor=joint.tolist(),changed=(outputs!=top(base)).tolist(),
                                 follows_donor=((outputs==33-gold)&joint).tolist(),matches= (outputs==32+gold).tolist())
            base_enter['arm'][layer]=stats
        rows.append(base_enter)
    for mode in ['text','sound']:
        a=[item for item in rows if item['mode']==mode]
        groups=defaultdict(list)
        for j,r in enumerate(a):groups[r['category']].append(j)
        rng=np.random.default_rng(SEED)
        ids=np.concatenate([rng.choice(g,size=(5000,len(g))) for g in groups.values()],axis=1)
        out=dict(n=len(a),original_accuracy=np.mean([v['hit'] for v in a]).item(),
                 original_same=sum(s['top'] for v in a for s in v['replay']),
                 max_delta=max(s['max_delta'] for v in a for s in v['replay']),layer={})
        for layer in LAYERS:
            s={}
            arms=[r['arm'][str(layer)] for r in a]
            for name in ['first','second','both','random','self']:
                group=[i[name] for i in arms]
                shift=np.array([g['shift'] for g in group]).mean(1)
                cmp={}
                for control in ['both','random']:
                    if name not in ('first','second'):continue
                    d=shift-np.array([g[control]['shift'] for g in arms]).mean(1)
                    cmp[control]=dict(mean=d.mean().item(),ci=np.quantile(d[ids].mean(1),[.025,.975]).tolist())
                s[name]=dict(shift=shift.mean().item(),ci=np.quantile(shift[ids].mean(1),[.025,.975]).tolist(),
                      reversal=int(np.array([g['counter'] for g in group]).sum()),
                      eligible=int(np.array([g['clean_donor'] for g in group]).sum()),
                      donor_follow=int(np.array([g['follows_donor'] for g in group]).sum()),
                      agree=float(np.mean([g['matches'] for g in group])),comparison=cmp)
            out['layer'][layer]=s
        print(mode,out)
        report[mode]=out
    save('summary.json',report)
    save('recordings.json',rows)

if __name__=='__main__':main()
