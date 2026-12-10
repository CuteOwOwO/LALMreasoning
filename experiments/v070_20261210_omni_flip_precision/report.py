from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
# run.py shares a name with the imported v069 module; load by its actual file.
import importlib.util
spec=importlib.util.spec_from_file_location('precision',HERE/'run.py')
work=importlib.util.module_from_spec(spec)
spec.loader.exec_module(work)
from binding import bank


def main():
    cases=json.loads((HERE/'comparisons.json').read_text())
    results=json.loads((HERE/'results.json').read_text())
    meta={r['id']:r for r in json.loads((work.V64/'manifest.json').read_text())}
    v=work.evaluator(False);counts=Counter();ids=set();sources=set();ex=None;priority=None
    for id_,arms in cases.items():
        r=meta[id_];a=r['animal'];data=results[id_];qs={e['id']:e for e in bank(a)}
        for arm,tests in arms.items():
            ok=work.matched(v,data['identity'],data[arm],a)
            for t in tests:
                m=work.margins(data,arm,t['key'])
                same=bool(np.all(np.sign(m)==np.sign(t['bf16'])))
                group='flip' if t['flip'] else 'unchanged'
                counts[group+'_all']+=1
                counts[group+'_signs_repeated']+=int(same)
                counts[group+'_also_recognition_matched']+=int(ok and same)
                if group=='flip' and ok and same:
                    ids.add(id_);sources.add((a,r['source']))
                    q=qs[t['key']];gold=q['gold'][a]
                    improve=m[1]*(-1)**(1-gold)>0
                    counts['confirmed_improved' if improve else 'confirmed_worsened']+=1
                    rank=(int(a=='dog'),min(map(abs,m)))
                    if priority is None or rank>priority:
                        priority=rank
                        ex=dict(id=id_,source=r['source'],animal=a,arm=arm,question=q['prompt'],gold=q['labels'][gold],
                            choices=q['labels'],predictions=[q['labels'][int(n>0)] for n in m],
                            signed_gold_fp32=[n*(-1)**(1-gold) for n in m],
                            signed_gold_bf16=[n*(-1)**(1-gold) for n in t['bf16']],
                            two_recognition_probabilities=[[round(x,6) for x in v.rec(data[n])[1][:,work.ANIMALS.index(a)]] for n in ('identity',arm)])
    work.write(HERE/'summary.json',dict(counts=counts,confirmed_items=len(ids),confirmed_sources=len(sources),example=ex))

if __name__=='__main__':
    main()
