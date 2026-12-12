"""Compare both models on one frozen four-cell prompt set."""
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v122_*'))))
from cohort import load, recognition, V121

spec=importlib.util.spec_from_file_location('v121_summary',V121/'analyze.py')
v121=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v121)

data={'audio':list(load(V121)), 'omni':list(load(HERE,'omni'))}
gates={}
for model,blocks in data.items():
    recognized=set()
    matched=set()
    for b,items in blocks:
        for e in (0,1):
            d=recognition(items,e)
            k=b['id'],e
            if min(d.values())>=math.log(9):
                recognized.add(k)
                p={k:1/(1+math.exp(-v)) for k,v in d.items()}
                if max(abs(p['sound',r]-p['text',r]) for r in (0,1))<=.05:
                    matched.add(k)
    gates[model]={'recognized':recognized,'matched':matched}
common=set.intersection(*(g['recognized'] for g in gates.values()))
common_matched=set.intersection(*(g['matched'] for g in gates.values()))
out={}
for model,blocks in data.items():
    subsets=dict(**gates[model],common=common,common_matched=common_matched)
    summaries={}
    for method in ('top1','candidate'):
        for name in ('all',*subsets):
            inputs=[]
            for block,items in blocks:
                selected={e for e in (0,1) if name=='all' or (block['id'],e) in subsets[name]}
                inputs.append((block,[r for _,r in items],{name:selected}))
            summaries[method+'/'+name]=v121.summarize(inputs,method,name)
    out[model]=dict(summaries=summaries,cohorts={k:len(v) for k,v in subsets.items()})
(HERE/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print({m:x['cohorts'] for m,x in out.items()})
