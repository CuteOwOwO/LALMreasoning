import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
V72,V76=[next(HERE.parent.glob(f'v{v:03}_*')) for v in (72,76)]
sys.path.insert(0,str(V72))
from report import matched,point,ANIMALS,MODES,write

def main():
    raw=json.loads((HERE/'raw.json').read_text());new=json.loads((V76/'raw.json').read_text())
    gate=json.loads((V76/'summary.json').read_text())['gate'];qs=json.loads((V76/'tasks.json').read_text())
    def accuracy(record):
        a=record['animal'];bank=qs[a];scores=[]
        for q in bank:
            if q['id'].startswith('owner_') and int(q['id'].split('_')[1]) in gate:
                z=record['answers'][q['id']]['logits'];g=q['gold'][a]
                scores.append((np.sign(z[g]-z[1-g])+1)/2)
        return float(np.mean(scores))
    out={}
    for tag in ('native','eight'):
        result=out[tag]={}
        for a in ANIMALS:
            refs={m:raw[f'{tag}/{a}/{m}'] for m in MODES}
            hits={}
            for k,r in new.items():
                if k.startswith('control') or r['animal']!=a:continue
                modes=MODES if r['family']=='five_off' else MODES[:2]
                valid=[m for m in modes if matched(point(refs[m],a),point(r,a))]
                if valid:hits[k]=dict(modes=valid,synthetic=accuracy(r),reference=float(np.mean([accuracy(refs[m]) for m in valid])))
            result[a]=dict(per_mode={m:accuracy(r) for m,r in refs.items()},n_matched_candidates=len(hits),matching=hits,
                           eligible=len([r for k,r in new.items() if not k.startswith('control') and r['animal']==a]))
    write(HERE/'summary.json',out)
if __name__=='__main__':main()
