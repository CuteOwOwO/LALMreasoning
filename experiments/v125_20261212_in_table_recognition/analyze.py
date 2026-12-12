"""Link event readout and rule application in the same prompt prefix."""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v122_*'))))
from cohort import load, recognition, V121

MODES=('text','tts','sound')


def hit(j,p):
    return j['labels'][j['gold']].casefold()==p['top'].strip().casefold()


def interval(values):
    x=np.asarray(values)
    sampled=np.random.default_rng(1251212).choice(x,size=(5000,len(x)))
    return [float(x.mean()),*np.quantile(sampled.mean(axis=1),[.025,.975]).tolist()]


old={b['id']:(b,rows) for b,rows in load(V121)}
gates=defaultdict(set)
data={}
for b,items in load(HERE,'audio'):
    b0, rows=old[b['id']]
    for e in (0,1):
        margins=recognition(rows,e)
        if min(margins.values())>=math.log(9):
            gates['recognized'].add((b['id'],e))
            p={k:1/(1+math.exp(-v)) for k,v in margins.items()}
            if max(abs(p['text',r]-p['sound',r]) for r in (0,1))<=.05:
                gates['matched'].add((b['id'],e))
    prompts=defaultdict(list)
    for j,p in items:
        key=tuple(j[k] for k in ('mode','event','row_order','col_order'))
        prompts[key].append((j,p))
    for j,p in rows:
        if j['task']!='shift' or j['mode']=='silence':
            continue
        key=tuple(j[k] for k in ('mode','event','row_order','col_order'))
        pair=prompts[key]
        assert len(pair)==2 and {k['gold'] for k,_ in pair}=={0,1}
        assert all(k['prefix'].split('Question:')[0]==j['prefix'].split('Question:')[0] and k['waves']==j['waves'] for k,_ in pair)
    data[b['id']]=(b0,rows,prompts)

out={}
for subset in ('all','recognized','matched'):
    readout=defaultdict(Counter)
    performance=defaultdict(Counter)
    candidate=defaultdict(Counter)
    sources=defaultdict(Counter)
    examples=[]
    for block_id,(b,rows,prompts) in data.items():
        for key, pairs in prompts.items():
            mode,e,r,c=key
            if subset!='all' and (block_id,e) not in gates[subset]:
                continue
            z=readout[b['pair'],mode]
            z['n']+=2
            z['correct']+=sum(hit(j,p) for j,p in pairs)
            z['both']+=all(hit(j,p) for j,p in pairs)
            z[f'physical_row_{e^r}_n']+=2
            z[f'physical_row_{e^r}_correct']+=sum(hit(j,p) for j,p in pairs)
            sources[mode,block_id,e]['passes']+=sum(p['logits'][j['gold']]-p['logits'][1-j['gold']]>=math.log(9) for j,p in pairs)
            candidate[mode,b['pair']]['n']+=2
            candidate[mode,b['pair']]['correct']+=sum(p['logits'][j['gold']]>p['logits'][1-j['gold']] for j,p in pairs)
        for j,p in rows:
            if j['task']!='shift' or j['mode']=='silence':
                continue
            mode,e,r,c=(j[k] for k in ('mode','event','row_order','col_order'))
            if subset!='all' and (block_id,e) not in gates[subset]:
                continue
            pair=prompts[mode,e,r,c]
            z=performance[b['pair'],mode]
            passed=all(hit(k,v) for k,v in pair)
            row_score=next((i//2 for i,w in enumerate(j['labels']) if w.casefold()==p['top'].strip().casefold()),None)
            shift_score=next((i%2 for i,w in enumerate(j['labels']) if w.casefold()==p['top'].strip().casefold()),None)
            z['n']+=1
            z['wrong_name']+=not hit(j,p)
            z['both_readouts_correct']+=passed
            z['name_correct_given_readouts']+=passed and hit(j,p)
            z['event_row_correct_given_readouts']+=passed and row_score==e
            z['shift_col_correct_given_readouts']+=passed and shift_score==j['shift']
            z['wrong_name_with_both_readouts_correct']+=passed and not hit(j,p)
            z['only_shift_correct_given_readouts']+=passed and shift_score==j['shift'] and row_score not in (None,e)
            if subset=='matched' and passed and mode=='sound' and row_score not in (None,e) and len(examples)<8:
                examples.append(dict(source=b['targets'][e]['source'], name_prompt=j['prefix'], name=p['top'],
                                     gold=j['labels'][j['gold']], readout=[dict(prompt=k['prefix'],top=v['top']) for k,v in pair]))
    result={}
    for m in MODES:
        c=Counter()
        p=Counter()
        q=Counter()
        values=[]
        for (_,mode),z in readout.items():
            if mode==m:
                c.update(z)
                values.append(z['correct']/z['n'])
        for (pair,mode),z in performance.items():
            if mode==m:
                p.update(z)
        for (mode,_),z in candidate.items():
            if mode==m:
                q.update(z)
        result[m]=dict(readout=c, readout_top1_ci=interval(values), candidate=q, paired=p,
                       all_eight_ge90=sum(s['passes']==8 for (mode,_,_),s in sources.items() if mode==m))
    out[subset]=dict(results=result,examples=examples)
(HERE/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v['results']['sound'] for k,v in out.items()})
