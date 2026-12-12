from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v122_*'))))
from cohort import load
sys.path.insert(0,str(next(HERE.parent.glob('v081_*'))))
from common import CONCEPTS

SEED=1231212
REF='neutral'


def tally(job,row):
    labels=[w.casefold() for w in job['labels']]
    top=row['top'].strip().casefold()
    if top not in labels:
        return (0,0,0,1)
    i=labels.index(top)
    g=job['gold']
    return (int(i==g),int(i//2==g//2),int(i%2==g%2),0)


scores=defaultdict(list)
examples=[]
source_results=defaultdict(lambda:defaultdict(list))
source_gold={}
by_prompt=defaultdict(dict)
for b,items in load(HERE,'audio'):
    for j,p in items:
        score=tally(j,p)
        scores[b['pair'],j['hint']].append(score)
        source_results[j['source']][j['hint']].append(score)
        key=(j['source'],j['row_order'],j['col_order'],j['shift'])
        by_prompt[key][j['hint']]=score
        if j['hint']==REF:
            scores[b['pair'],'original'].append(tally(j,j['baseline']))
        if (j['hint']=='correct' and tally(j,p)[0] and not tally(j,j['baseline'])[1]
                and len(examples)<8):
            examples.append(dict(source=j['source'], prompt=j['prefix'], correct=j['labels'][j['gold']],
                                 original=j['baseline']['top'], new=p['top']))
conditions=sorted({k for _,k in scores})
pairs=sorted({p for p,_ in scores})
tables={k:np.array([np.mean(scores[p,k],axis=0) for p in pairs]) for k in conditions}
rng=np.random.default_rng(SEED)
draw = rng.integers(len(pairs),size=(5000,len(pairs)))
result={}
for k,table in tables.items():
    diffs=table-tables[REF]
    result[k]=dict(n=sum(len(scores[p,k]) for p in pairs), rates=table.mean(axis=0).tolist(),
                   vs_neutral=diffs.mean(axis=0).tolist(),
                   ci=np.quantile(diffs[draw].mean(axis=1),[.025,.975],axis=0).tolist())
raw=json.loads((HERE/'captions.json').read_text())['predictions']
original=json.loads((HERE/'templates.json').read_text())
v121={b['id']:b for b in json.loads(next(HERE.parent.glob('v121_*/manifest.json')).read_text())['blocks']}
for b in original['blocks']:
    for j in b['captions']:
        source_gold[j['source']]=v121[b['id']]['targets'][j['event']]['category']
patterns={name:re.compile(r'\b(?:'+pattern+r')\b',re.I) for name,_,pattern in CONCEPTS}
groups=defaultdict(list)
for source, v in raw.items():
    found={name for name,pattern in patterns.items() if pattern.search(v['phrase'])}
    group='gold_only' if found=={source_gold[source]} else 'other_or_unmatched'
    groups[group].append(source)
caption_audit={k:dict(n=len(ids), top_rates={condition:np.mean([source_results[source][condition]
                                                                for source in ids],axis=(0,1)).tolist()
                                            for condition in ('self','neutral')}) for k,ids in groups.items()}
paired_row_flip = {'total':len(by_prompt), 'correct_hint_right_incorrect_hint_wrong':0,
                   'both_hints_correct_shift':0, 'row_flip_and_both_correct_shift':0}
for variants in by_prompt.values():
    assert set(variants)=={'self','neutral','correct','incorrect'}
    right,wrong=variants['correct'],variants['incorrect']
    flipped=right[1] and not wrong[1] and not wrong[3]
    held_shift=right[2] and wrong[2]
    paired_row_flip['correct_hint_right_incorrect_hint_wrong'] += int(flipped)
    paired_row_flip['both_hints_correct_shift'] += int(held_shift)
    paired_row_flip['row_flip_and_both_correct_shift'] += int(flipped and held_shift)
out=dict(paired_row_flip=paired_row_flip,metrics=['exact_name','event_row','shift_column','outside'],conditions=result,
         caption_count=len(raw),empty_captions=sum(not a['phrase'] for a in raw.values()),
         caption_regex_diagnostic=caption_audit,examples=examples)
(HERE/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:[round(100*x,1) for x in v['rates']] for k,v in result.items()})
