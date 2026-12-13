"""Frozen held-out experiment. Book A for fit and tuning, book B for final evaluation."""
from analyze import ROOT,V81,read,save,group_center,corr,sha,np

def standardize(train,other):
    scale=train.std(0)
    scale=np.where(scale>1e-8,scale,1)
    return (train-train.mean(0))/scale,(other-train.mean(0))/scale

def model(tr, te, y, lam):
    a,b=standardize(tr,te)
    kernel=a@a.T/max(a.shape[-1],1)
    cross=b@a.T/max(a.shape[-1],1)
    return y.mean(0)+cross@np.linalg.solve(kernel+lam*np.eye(len(a)),y-y.mean(0))

def target(data):
    return np.asarray([r['margin'] for r in data]).mean((-1,-2))

def evaluate(p,y,cats):
    out=dict(rmse=float(np.mean((p-y)**2)**.5),r=corr(group_center(p,cats),group_center(y,cats)))
    for name,a,b in [('operations',p,y),('interaction',p-p.mean(1,keepdims=True),y-y.mean(1,keepdims=True))]:
        a,b=group_center(a,cats),group_center(b,cats)
        total=good=0
        for i in range(len(a)):
            k=np.flatnonzero((cats[i]==cats)&(np.arange(len(cats))>i))
            z=np.sign(a[i]-a[k])*np.sign(b[i]-b[k])
            good+=((z+1)/2).sum()
            total+=z.size
        out[name]=dict(r=corr(a,b),concordance=float(good/total),n=total)
    return out

def main():
    data=[r for r in read(ROOT/'recordings.json') if r['mode']=='sound']
    categories=np.array([r['animal'] for r in data])
    folds=np.array([r['clip']['fold'] for r in data])
    assert set(folds)=={1,2,3,4,5}
    y=target(data)
    acoustic_path=V81/'acoustic_style_features.json'
    embedding_path=V81/'features_sound.npz'
    acoustic=read(acoustic_path)
    embeddings=np.load(embedding_path)
    features=np.array([acoustic[r['clip']['id']+'_sound'][1:5] for r in data])
    rec=np.array([r['old']+[x[0] for x in r['rec']] for r in data])
    key={label:i for i,label in enumerate(embeddings['ids'])}
    index=[key[r['clip']['id']+'_sound'] for r in data]
    e=embeddings['entrance'][index].astype(float)
    e=e/np.linalg.norm(e,axis=-1,keepdims=True)
    train=np.flatnonzero(folds<5)
    test=np.flatnonzero(folds==5)
    catlist=np.unique(categories)
    assert (categories[train,None]==catlist).sum(0).min()>1 and (categories[test,None]==catlist).sum(0).min()>1
    ops=[0,1,2]

    def run(X,train,test,op,reg,compress):
        a,b=y[train,0][:,op],y[test,1][:,op]
        ctr=np.array([a[categories[train]==c].mean(0) for c in catlist])
        vals=np.searchsorted(catlist,categories)
        p=ctr[vals[test]]
        if X is not None:
            if compress:
                c=X[train,8:].mean(0)
                _,_,basis=np.linalg.svd(X[train,8:]-c,full_matrices=False)
                X=np.column_stack([X[:,:8],(X[:,8:]-c)@basis[:8].T])
            feature_mean=np.asarray([X[train[categories[train]==c]].mean(0) for c in catlist])
            xr=X-feature_mean[vals]
            p+=model(xr[train],xr[test],a-ctr[vals[train]],reg)
        return p,b

    def tune(X,op,compress):
        losses={}
        for l in [.01,.1,1,10]:
            terms=[]
            for k in range(1,5):
                tr=train[folds[train]!=k]
                va=train[folds[train]==k]
                if not len(va) or not set(categories[va])<=set(categories[tr]):continue
                p,_=run(X,tr,va,op,l,compress)
                terms.extend(((p-y[va,0][:,op])**2).ravel())
            losses[l]=float(np.mean(terms))
        return min(losses,key=losses.get)

    summary={}
    text=np.array([r['hit'] for r in read(ROOT/'recordings.json') if r['mode']=='text'])
    results=read(ROOT/'summary.json')['text']['by_pair']
    pair_rates=np.array(list(results.values())).mean(-1)
    good=np.flatnonzero((text.mean((0,3,4))>=.80).all(0)&((pair_rates>=.75).sum(0)>=5).all(0)).tolist()
    for label,op in [('all',ops),('passed_text',good)]:
        if not op: continue
        summary[label]={}
        for name,X in [('category_operation',None),('acoustic_recognition',np.column_stack([features,rec])),
                       ('add_entrance',np.column_stack([features,rec,e]))]:
            compress=name=='add_entrance'
            reg=tune(X,op,compress) if X is not None else None
            p,b=run(X,train,test,op,reg,compress)
            s=evaluate(p,b,categories[test])
            summary[label][name]=dict(**s,lambda_=reg)
        print(label,summary[label],flush=True)
    save('prediction.json',dict(n_train=len(train),n_test=len(test),
        ids_test=[data[i]['clip']['id'] for i in test],acoustic=sha(acoustic_path),embeddings=sha(embedding_path),metrics=summary))

if __name__=='__main__':main()
