"""Count matched, opposite hard decisions, including unique source recordings."""
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
V64=next(HERE.parent.glob('v064_*'))
V68=next(HERE.parent.glob('v068_*'));sys.path.insert(0,str(V68))
from binding import bank,gate
from evaluation import evaluator
from design import write
ARMS=('A+15','A-15','A+35','A-35','B+35','B-35')

def main():
    meta=json.loads((V64/'manifest.json').read_text())
    keep,_=gate(False)
    ps=[e for e in keep['owner'] if e>=4]
    v=evaluator(False)
    counts=Counter();seen=set();sources=set();changed_items=set();ex=None
    flip_only=Counter();robust_items=set();robust_sources=set();example_priority=(-1,-1,-1.)
    for i,r in enumerate(meta):
        if r['fold']<4:continue
        data=json.loads((HERE/f'shard{i%3}'/(r['id']+'.json')).read_text())
        a=r['animal'];p,ok,h,l=v.point(data['identity'],a)
        table={q['id']:q for q in bank(a)[2:]}
        for m in ARMS:
            q,ok2,h2,l2=v.point(data[m],a)
            tv=float(np.max(abs(p-q).sum(1)/2))
            if not (ok and ok2 and tv<=.05 and max(abs(h-h2))<=.05 and max(abs(l-l2))<=1):continue
            counts['match_pairs']+=1
            for e in ps:
                for inv in (0,1):
                    k=f'owner_{e}_{inv}';ids=table[k]['gold'][a]
                    z=[np.diff(data[n]['answers'][k]['logits'])[0]*(-1)**(1-ids) for n in ('identity',m)]
                    seen.add(r['id'])
                    counts['comparisons']+=1
                    if z[0]*z[1]<0:
                        direction='improved' if z[1]>0 else 'worsened'
                        counts[direction]+=1;flip_only[a]+=1;sources.add((a,r['source']));changed_items.add(r['id'])
                        robust=min(abs(t) for t in z)>.25
                        if robust:
                            counts['both_margins_over_025']+=1
                            robust_sources.add((a,r['source']))
                            robust_items.add(r['id'])
                        priority=(int(robust),int(a=='dog'),min(abs(t) for t in z))
                        if priority>example_priority:
                            example_priority=priority
                            ex=dict(animal=a,id=r['id'],source=r['source'],arm=m,question=table[k]['prompt'],
                                    labels=table[k]['labels'],gold=table[k]['labels'][ids],signed_margins=z,
                                    native_true_class=[float(p[:,v.ANIMALS.index(a)].min()),float(q[:,v.ANIMALS.index(a)].min())],
                                    recognition_tv=tv)
                    elif 0 in z:counts['tie_on_one_or_both']+=1
                    else:counts['same_non_tied']+=1
    write(HERE/'matched_cases.json',dict(counts=dict(counts),flips_by_animal=dict(flip_only),sources_with_flip=len(sources),
          robust_items=len(robust_items),robust_sources=len(robust_sources),eligible_items=len(seen),items_with_flip=len(changed_items),example=ex))
if __name__=='__main__':main()
