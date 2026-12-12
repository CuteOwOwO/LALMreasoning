from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v122_*'))))
from cohort import load, recognition, V121
sys.path.insert(0,str(next(HERE.parent.glob('v081_*'))))
from common import CONCEPTS

PATTERNS={key:re.compile(r'\b(?:'+pat+r')\b',re.I) for key,_,pat in CONCEPTS}
MODES=('text','tts','sound')


def words(text):
    return {key for key,pattern in PATTERNS.items() if pattern.search(text)}


def sigmoid(x):
    return 1/(1+math.exp(-x))


old={b['id']:rows for b,rows in load(V121)}
counts=defaultdict(Counter)
matched=defaultdict(Counter)
by_pair=defaultdict(Counter)
scored=[]
for b,items in load(HERE,'audio'):
    cache={}
    gates={}
    for j,r in items:
        hit=words(r['text'])
        gold=j['category']
        key=j['mode'],j['event'],j['context'],j['row_order']
        status='correct' if hit=={gold} else ('none' if not hit else ('multiple' if len(hit)>1 else 'wrong'))
        cache[key]=(status,r['text'])
        if j['event'] not in gates:
            rec=recognition(old[b['id']],j['event'])
            passed=min(rec.values())>=math.log(9)
            delta=max(abs(sigmoid(rec['text',i])-sigmoid(rec['sound',i])) for i in (0,1))
            gates[j['event']]=['all']+(['recognized'] if passed else [])+(['matched'] if passed and delta<=.05 else [])
        for gate in gates[j['event']]:
            counts[gate,j['mode'],j['context']][status]+=1
            by_pair[gate,j['mode'],b['pair']][j['context'],status]+=1
        scored.append(dict(source=j['source'], id=b['id'], category=gold, mode=j['mode'],
                           context=j['context'],row=j['row_order'], text=r['text'], tags=sorted(hit), status=status))
    for j,r in old[b['id']]:
        if j['task']!='shift' or j['mode']=='silence' or j['col_order']!=0:
            continue
        m,e=j['mode'],j['event']
        now=cache[m,e,'table',j['row_order']][0]=='correct'
        both=all(cache[m,e,'table',i][0]=='correct' for i in (0,1))
        idx=next((i for i,w in enumerate(j['labels']) if w.casefold()==r['top'].strip().casefold()),None)
        for gate in gates[e]:
            z=matched[gate,m]
            z['name_trials']+=1
            z['name_wrong']+=idx!=j['gold']
            z['same_prefix_named_correctly']+=now
            z['name_wrong_but_named_correctly']+=idx!=j['gold'] and now
            if both:
                z['both_orders_named_correctly']+=1
                z['name_correct_on_both_order_subset']+=idx==j['gold']
                z['wrong_event_right_shift_on_both_order_subset']+=idx is not None and idx//2!=e and idx%2==j['shift']
                z['event_correct_on_both_order_subset']+=idx is not None and idx//2==e

contrasts={}
for cohort in ('all','recognized','matched'):
    for mode in MODES:
        values=[]
        for (g,m,p),c in sorted(by_pair.items()):
            if (g,m)!=(cohort,mode):
                continue
            def rate(context):
                return c[context,'correct']/sum(v for (s,_),v in c.items() if s==context)
            values.append(rate('table')-rate('none'))
        draw=np.random.default_rng(1271212).choice(values,size=(5000,len(values))).mean(axis=1)
        contrasts[f'{cohort}/{mode}']=[float(np.mean(values)),*np.quantile(draw,[.025,.975]).tolist()]

def key_string(d):
    return {'/'.join(k):v for k,v in sorted(d.items())}

out=dict(counts=key_string(counts),paired=key_string(matched),table_minus_no_table=contrasts,scored=scored)
(HERE/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in out['counts'].items():
    print(k, v)
print('same prefix',out['paired']['matched/sound'])
