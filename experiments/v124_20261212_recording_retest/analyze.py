from collections import defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v122_*'))))
from cohort import load

SEED=1241212
FEATURES=next(HERE.parent.glob('v081_*/acoustic_style_features.json'))
features=json.loads(FEATURES.read_text())


def margin(job,row):
    gold=job['gold']
    return row['logits'][gold]-max(x for i,x in enumerate(row['logits']) if i!=gold)


def accuracy(job,row):
    return int(row['top'].strip().casefold()==job['labels'][job['gold']].casefold())


def standardize_within(x,groups):
    values=np.array(x,dtype=float,copy=True)
    for g in np.unique(groups):
        mask=groups==g
        values[mask]-=values[mask].mean(axis=0)
    return values


def corr(a,b):
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denom) if denom else 0.


def cv_rmse(x,y,fold):
    err=[]
    for f in np.unique(fold):
        train=fold!=f
        mean=x[train].mean(0)
        scale=x[train].std(0)
        scale[scale==0]=1
        v=(x-mean)/scale
        target_mean=y[train].mean()
        beta=np.linalg.solve(v[train].T@v[train]+np.eye(x.shape[1]), v[train].T@(y[train]-target_mean))
        err.extend((v[~train]@beta+target_mean-y[~train])**2)
    return float(np.sqrt(np.mean(err)))


def summarize(rows):
    rows=sorted(rows,key=lambda r:r['source'])
    labels=np.array([r['concept'] for r in rows])
    folds=np.array([r['pair'] for r in rows])
    vals=standardize_within([[r['original'],r['a'],r['b'],r['recognition']] for r in rows],labels)
    original,a,b,recognition=vals.T
    acc_a,acc_b=standardize_within([[r['accuracy_a'],r['accuracy_b']] for r in rows],labels).T
    observed=corr(a,b)
    rng=np.random.default_rng(SEED)
    clusters=[np.flatnonzero(folds==f) for f in np.unique(folds)]
    bootstrap=[]
    permutation=[]
    concept_groups=[np.flatnonzero(labels==g) for g in np.unique(labels)]
    for picked in rng.integers(len(clusters),size=(5000,len(clusters))):
        idx=np.concatenate([clusters[q] for q in picked])
        bootstrap.append(corr(a[idx],b[idx]))
        shuffled=b.copy()
        for ind in concept_groups:
            shuffled[ind]=rng.permutation(b[ind])
        permutation.append(corr(a,shuffled))
    ranks=[]
    agreements=[]
    concepts={}
    for ind in concept_groups:
        if len(ind)<2:
            continue
        ra,rb=rankdata(a[ind]),rankdata(b[ind])
        rank_corr=corr(ra-ra.mean(),rb-rb.mean())
        ranks.append(rank_corr)
        concepts[str(labels[ind[0]])]=dict(n=len(ind),spearman=rank_corr)
        for i,j in combinations(ind,2):
            x,y=a[i]-a[j],b[i]-b[j]
            if x and y:
                agreements.append(int(x*y>0))
    # Within-concept centering uses the test group's targets as a scoring reference.
    # Coefficients are trained only on the other event pairs.
    acoustic=standardize_within([r['acoustic'] for r in rows],labels)
    x=np.column_stack([recognition,acoustic])
    return dict(n=len(rows), event_pairs=len(clusters),pearson=observed,
                pearson_ci=np.quantile(bootstrap,[.025,.975]).tolist(),
                permutation_p=(1+sum(z>=observed for z in permutation))/(1+len(permutation)),
                within_concept_spearman=float(np.mean(ranks)), ordering_agreement=float(np.mean(agreements)),
                ordering_pairs=len(agreements), v121_vs_a=corr(original,a), v121_vs_b=corr(original,b),
                recognition_vs_b=corr(recognition,b), accuracy_pearson_exploratory=corr(acc_a,acc_b),
                pair_held_out_rmse=dict(baseline=cv_rmse(x,b,folds),plus_a=cv_rmse(np.column_stack([x,a]),b,folds)),
                per_concept=concepts)


by_source={}
data=defaultdict(list)
correct=defaultdict(list)
row_position=defaultdict(list)
old=defaultdict(dict)
for block,items in load(HERE,'audio'):
    for job,row in items:
        k=job['source']
        original_key=(job['row_order'],job['col_order'],job['shift'])
        old[k][original_key]=margin(job,job['baseline'])
        data[k,job['repeat']//2].append(margin(job,row))
        correct[k,job['repeat']//2].append(accuracy(job,row))
        physical_row=job['event']^job['row_order']
        row_position[k,job['repeat']//2,physical_row].append(margin(job,row))
        by_source[k]=dict(source=k, pair=block['pair'], concept=job['concept'],
                          recognition=job['recognition_margin'],delta=job['recognition_delta'],
                          acoustic=[features[job['recording']+'_sound'][i] for i in (1,2,3,4)])
for k,row in by_source.items():
    assert len(old[k])==8 and all(len(data[k,i])==16 for i in (0,1))
    row.update(original=float(np.mean(list(old[k].values()))),a=float(np.mean(data[k,0])),b=float(np.mean(data[k,1])),
               accuracy_a=float(np.mean(correct[k,0])),accuracy_b=float(np.mean(correct[k,1])))
    row['by_gold_row'] = [[float(np.mean(row_position[k,half,position])) for position in (0,1)]
                          for half in (0,1)]
rows=list(by_source.values())
labels=np.array([r['concept'] for r in rows])
positions=standardize_within([r['by_gold_row'] for r in rows],labels)
position_correlation=[corr(positions[:,0,p],positions[:,1,p]) for p in (0,1)]
summary=dict(recognized=summarize(rows),matched=summarize([r for r in rows if r['delta']<=.05]),
             exploratory_pearson_by_gold_row=position_correlation, acoustic_feature_sha256=hashlib.sha256(FEATURES.read_bytes()).hexdigest(), recordings=rows)
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print({k:{m:v for m,v in summary[k].items() if m!='per_concept'} for k in ('recognized','matched')})
