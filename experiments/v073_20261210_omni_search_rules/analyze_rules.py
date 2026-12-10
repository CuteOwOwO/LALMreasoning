"""Leave an entire seed bank out and evaluate weighted prediction risk."""
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
V72=next(HERE.parent.glob('v072_*'));sys.path.insert(0,str(V72))
from report import load_candidates,ANIMALS,METHODS,MODES,write

def features(row,model,task):
    x=[float(row['animal']==a) for a in ANIMALS]+[float(row['method']==m) for m in METHODS]
    if 'screen' in model or task=='owner':x.append(row['screen_prob'])
    if task=='owner':x.extend(row['rec'])
    if 'geometry' in model:x.extend(row['weight']+row['energy']+[row['cosine'],row['residual']])
    return x

def predict(train,test,task,model):
    y=np.array([r[task] for r in train]);weight=np.array([r['wt'] for r in train])
    if len(np.unique(y))==1:return np.full(len(test),y[0],dtype=float)
    x=np.array([features(r,model,task) for r in train]);new=np.array([features(r,model,task) for r in test])
    scale=StandardScaler().fit(x,sample_weight=weight)
    if task=='named':
        est=LogisticRegression(C=1,max_iter=3000).fit(scale.transform(x),y,sample_weight=weight)
        return est.predict_proba(scale.transform(new))[:,1]
    est=Ridge(alpha=10).fit(scale.transform(x),y,sample_weight=weight)
    return np.clip(est.predict(scale.transform(new)),0,1)

def main():
    rows,_,_,_,_=load_candidates()
    summary={};preds=[]
    for fold in (1,2):
        for task in ('named','owner'):
            data=[r for r in rows if 'named' in r and (task=='named' or r['named'])]
            train=[r for r in data if r['fold']!=fold];test=[r for r in data if r['fold']==fold]
            scores={};summary[f'test{fold}/{task}']=dict(train=len(train),n=len(test),mse=scores)
            if not train or not test:continue
            ys=np.array([r[task] for r in test])
            for model in (('base','geometry','screen','geometry_screen') if task=='named' else ('screen','geometry_screen')):
                yhat=predict(train,test,task,model)
                scores[model]=float(np.average((ys-yhat)**2,weights=[r['wt'] for r in test]))
                preds.extend(dict(fold=fold,animal=r['animal'],key=r['key'],model=model,task=task,actual=float(y),prediction=float(p))
                             for r,y,p in zip(test,ys,yhat))
    write(HERE/'summary.json',summary);write(HERE/'predictions.json',preds)
if __name__=='__main__':main()
