from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from cohort import load, recognition

HERE = Path(__file__).resolve().parent
MODELS = ('audio','omni')
SEED = 1221212
MODES = ('text','tts','sound')


def interval(values):
    values = np.asarray(values)
    samples = np.random.default_rng(SEED).choice(values, size=(5000,len(values)))
    lo, hi = np.quantile(samples.mean(axis=1),[.025,.975])
    return [values.mean(),float(lo),float(hi)]


def summarize(blocks, subset, eligible):
    bucket = defaultdict(list)
    counts = defaultdict(int)
    for b, items in blocks:
        for j,p in items:
            if j['task']!='query' or (b['id'],j['event']) not in eligible:
                continue
            gold = j['gold']
            correct = j['labels'][gold].casefold() == p['top'].strip().casefold()
            margin = p['logits'][gold] - p['logits'][1-gold]
            key = (j['mode'],j['intro'],j['query'])
            bucket[b['pair'],key].append((int(correct), int(margin>0)+.5*int(margin==0),margin))
            counts[key]+=1
    keys = sorted(counts)
    pairs = sorted({pair for pair,_ in bucket})
    if not pairs:
        return dict(subset=subset,recordings=0,pairs=[],accuracy={},extra_reversal_loss={})
    averages = {(p,k):np.mean(bucket[p,k],axis=0) for p in pairs for k in keys}
    acc = {str(k):dict(n=counts[k],means=np.mean([averages[p,k] for p in pairs],axis=0).tolist()) for k in keys}
    effects={}
    for reference in ('text','tts'):
        def extra(p,i):
            def difference(m):
                return averages[p,(m,i,0)][0] - averages[p,(m,i,1)][0]
            return difference('sound')-difference(reference)
        effects[reference]={
            'original':interval([extra(p,0) for p in pairs]),
            'neutral':interval([extra(p,1) for p in pairs]),
            'original_minus_neutral':interval([extra(p,0)-extra(p,1) for p in pairs]),
        }
    return dict(subset=subset,recordings=len(eligible),pairs=pairs,accuracy=acc,extra_reversal_loss=effects)


data = {m:list(load(HERE,m)) for m in MODELS}
eligible = {}
for m,blocks in data.items():
    eligible[m] = {(b['id'],e) for b,items in blocks for e in (0,1)
                   if min(recognition(items,e).values())>=math.log(9)}
common = set.intersection(*eligible.values())
v112 = next(HERE.parent.glob('v112_*/jobs.json'))
earlier_pairs = {b['pair'] for b in json.loads(v112.read_text())['blocks']}
result = {}
for m,blocks in data.items():
    all_rows = {(b['id'],e) for b,_ in blocks for e in (0,1)}
    new_blocks = [(b,items) for b,items in blocks if b['pair'] not in earlier_pairs]
    new = {(b['id'],e) for b,_ in new_blocks for e in (0,1)}
    result[m] = {key:summarize(blocks,key,subset) for key,subset in
                 [('all',all_rows),('recognized',eligible[m]),('common',common),
                  ('other_pairs',new),('other_pairs_common',new & common)]}
(HERE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print('recordings',len(common), {m:len(a) for m,a in eligible.items()},'prior pairs',sorted(earlier_pairs))
