"""Paired category substitution and independent caption swap in v123 scores."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v122_*'))))
from cohort import load

def odds(row):
    l=row['logits']
    return np.logaddexp(l[2],l[3])-np.logaddexp(l[0],l[1])

effects=defaultdict(list)
audio_only=defaultdict(list)
flips=defaultdict(list)
for b,items in load(HERE,'audio'):
    cells={}
    for j,p in items:
        key=tuple(j[k] for k in ('row_order','col_order','shift','event','hint'))
        cells[key]=p
        if j['hint']=='neutral':
            cells[key[:-1]+('original',)]=j['baseline']
    for r,c,s in {(key[0],key[1],key[2]) for key in cells}:
        for hint in ('original','neutral','correct','incorrect','self'):
            left=cells.get((r,c,s,0,hint))
            right=cells.get((r,c,s,1,hint))
            if left is not None and right is not None:
                effects[b['pair'],hint].append(float(odds(right)-odds(left)))
        if all((r,c,s,e,h) in cells for e in (0,1) for h in ('correct','incorrect')):
            left=lambda e: odds(cells[r,c,s,e,'correct' if e==0 else 'incorrect'])
            right=lambda e: odds(cells[r,c,s,e,'incorrect' if e==0 else 'correct'])
            audio_only[b['pair'],'hold_caption_event_0'].append(float(left(1)-left(0)))
            audio_only[b['pair'],'hold_caption_event_1'].append(float(right(1)-right(0)))
            for e in (0,1):
                flips[b['pair'],'hold_audio'].append(float(right(e)-left(e)))

def summarize(data):
    result={}
    for name in sorted({k for _,k in data}):
        groups=[v for (p,k),v in sorted(data.items()) if k==name]
        x=np.array([np.mean(v) for v in groups])
        bootstrap=np.random.default_rng(1231212).choice(x,size=(5000,len(x))).mean(axis=1)
        result[name]=dict(n=sum(map(len,groups)),pairs=len(groups),mean=float(x.mean()),
                          ci=np.quantile(bootstrap,[.025,.975]).tolist())
    return result

result=dict(switch_sound_and_associated_caption=summarize(effects),
            switch_sound_on_same_oracle_caption=summarize(audio_only),
            switch_oracle_caption_on_same_sound=summarize(flips))
(HERE/'event_switch_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
