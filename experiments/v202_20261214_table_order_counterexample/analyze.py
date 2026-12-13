from build import ROOT,V193,SEED,build,sha,json,save,parent
from collections import defaultdict
import numpy as np

def read(p):return json.loads(p.read_bytes())

def load():
    out=[]
    for j in (0,1):
        rt=read(ROOT/f'runtime{j}.json')
        assert rt['manifest']==sha(ROOT/'manifest.json')
        for p,h in rt['scripts'].items():
            file=ROOT.parent/p
            if not file.exists() and file.parent.name=='v201_20261214_table_order_counterexample':
                file=ROOT/file.name
            assert sha(file)==h
    blocks=build()
    assert blocks==read(ROOT/'manifest.json')
    for b in blocks:
        sample=ROOT/f"omni{b['id']%2}"/f"{b['id']:03}.json"
        raw=read(sample)
        assert raw['id']==b['id'] and raw['manifest']==rt['manifest']
        ref=read(V193/f"omni{b['id']%2}"/sample.name)
        result=defaultdict(dict)
        audit=[]
        for row,z in zip(b['rows'],raw['rows'],strict=True):
            if row['reversed']==0:
                old=ref['rows'][row['ref']]
                audit.append(dict(same=z['top'][1]==old['top'][1],err=max(abs(a-v) for a,v in zip(z['fp'],old['fp']))))
            for c in row['cells']:
                assert c['gold']==row['gold']==b['target']^c['switch']^c['trade']^c['flip']
                key=(c['bank'],c['fmt'],c['op'],row['reversed'])
                k=(c['switch'],c['trade'],c['first'],c['second'],c['flip'])
                assert k not in result[key]
                g=c['gold']
                result[key][k]=(z['top'][1]==32+g,z['fp'][g]-z['fp'][1-g])
        assert len(result)==12 and all(len(a)==32 for a in result.values())
        sums={}
        for (bank,fmt,op,rev),a in result.items():
            s=np.array([a[k] for k in sorted(a)]).reshape((2,)*5+(2,))
            h=s[...,0].astype(bool)
            sums[f'{bank}_{fmt}_{op}_{rev}']=dict(accuracy=h.mean().item(),margin=s[...,1].mean().item(),
                switch_both=h.all(0).mean().item(),trade_both=h.all(1).mean().item())
        out.append(dict(mode=b['mode'],cohort=b['cohort'],pair=b['pair'],category=b['category'],file_hash=sha(sample),scores=sums,
                        replay=sum(x['same'] for x in audit),n=len(audit),max_err=max(x['err'] for x in audit)))
    return out

def report(out):
    summary={}
    for mode in ['text','sound','new','bridge']:
        rows=[b for b in out if b['mode']==mode or b['cohort']==mode]
        metrics=('accuracy','margin','switch_both','trade_both')
        keys=rows[0]['scores'].keys()
        cats=np.array([r['pair'] for r in rows])
        result={k:{m:float(np.mean([r['scores'][k][m] for r in rows])) for m in metrics} for k in keys}
        rng=np.random.default_rng(SEED)
        sample=rng.integers(6,size=(5000,6))
        contrasts={}
        for bank in range(2):
            for fmt in range(2):
                n=f'{bank}_{fmt}_1'
                d={}
                for m in metrics:
                    diff=np.array([r['scores'][n+'_1'][m]-r['scores'][n+'_0'][m] for r in rows])
                    units=np.array([diff[cats==p].mean() for p in range(6)])
                    d[m]=dict(mean=units.mean().item(),ci=np.quantile(units[sample].mean(1),[.025,.975]).tolist())
                contrasts[n]=d
        summary[mode]=dict(n=len(rows),scores=result,contrasts=contrasts,replay=sum(r['replay'] for r in rows),
                           replay_total=sum(r['n'] for r in rows),max_error=max(r['max_err'] for r in rows))
        print(mode,len(rows),'accuracy',[(k,round(v['accuracy'],4),round(v['switch_both'],4),round(v['trade_both'],4)) for k,v in result.items()])
    return summary

if __name__=='__main__':
    rows=load()
    save('summary.json',report(rows))
    save('recordings.json',rows)
