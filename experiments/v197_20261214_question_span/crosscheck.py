"""Check within-format intervention gains and equivalence to donor by the output head."""
from build import ROOT, build, save, json
from collections import Counter
import numpy as np
d={}
for b in build():
    z=json.loads((ROOT/'omni'/f"{b['id']:03}.json").read_bytes())
    n=16
    for key,arms in z['layers'].items():
        name=(b['mode'],key)
        s=d.setdefault(name,Counter())
        for i,r in enumerate(b['rows']):
            g=r['gold']
            clean=z['clean']
            for arm,flip in [('first',8),('second',4),('both',12)]:
                donor=clean[i^flip]
                out=arms[arm][i]
                s[arm+'_matches_donor']+=int(out['top']==donor['top'])
                s[arm+'_matches_recipient']+=int(out['top']==clean[i]['top'])
                s[arm+'_n']+=1
                if arm=='both':
                    s['both_matches_common_gold']+=int(out['top']==32+g)
                if key=='36_answer':
                    assert out==donor
out={'/'.join(k):dict(v) for k,v in d.items()}
for k,v in out.items():print(k,v)
save('crosscheck.json',out)
