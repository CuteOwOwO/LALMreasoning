"""Descriptive audit of individual owner decision changes in the strict half-detail subset."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def load(name):return json.loads((HERE/name).read_text())
def main():
    keep=load('summary.json')['scales']['0.5']['strict_ids']
    a,b=[load('scale_'+v+'.json')['raw'] for v in ('1','0.5')]
    qs=load('tasks.json');rows=[]
    for k in keep:
        animal=k.split('_')[0]
        for q in qs[animal][2:]:
            g=q['gold'][animal];pair=[r[k]['answers'][q['id']]['logits'] for r in (a,b)]
            margins=[z[g]-z[1-g] for z in pair]
            if margins[0]*margins[1]<0:
                rows.append(dict(id=k,animal=animal,prompt=q['prompt'],gold=q['labels'][g],margins=margins,
                        answers=[q['labels'][int(np.argmax(z))] for z in pair],free=[r[k]['free'] for r in (a,b)]))
    out=dict(compared=len(keep)*8,n=len(rows),improve=sum(r['margins'][1]>0 for r in rows),
             both_over_quarter=sum(min(map(abs,r['margins']))>.25 for r in rows),rows=rows)
    (HERE/'flip_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
