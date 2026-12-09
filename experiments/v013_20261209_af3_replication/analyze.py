#!/usr/bin/env python3
"""Train/validation/test dual ridge probes; no pretrained-model updates."""
import csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

ROOT=Path(__file__).resolve().parent
ALPHAS=[.001,.01,.1,1.,10.]
SEED=20261209

def probe(X,y,train,val,test):
    """Training-only centering and scale; alpha chosen only on validation."""
    X=np.asarray(X,dtype=np.float64);a=X[train];b=X[val];c=X[test]
    mean=a.mean(0);a=a-mean;b=b-mean;c=c-mean
    scale=max(float(np.sqrt(np.mean(np.sum(a*a,axis=1)))),1e-10)
    a/=scale;b/=scale;c/=scale
    classes=np.unique(y[train]);Y=(y[train,None]==classes[None,:]).astype(float)
    prior=Y.mean(0);Y-=prior
    G=a@a.T;e,U=np.linalg.eigh(G);e=np.maximum(e,0)
    rhs=U.T@Y;Kv=b@a.T;Kt=c@a.T
    best=None
    for alpha in ALPHAS:
        dual=U@(rhs/(e[:,None]+alpha))
        pv=classes[np.argmax(Kv@dual+prior,axis=1)]
        score=float(balanced_accuracy_score(y[val],pv))
        if best is None or score>best[0]+1e-12:
            best=(score,alpha,classes[np.argmax(Kt@dual+prior,axis=1)])
    score,alpha,pred=best
    return dict(validation_balanced_accuracy=score,alpha=alpha,
                test_balanced_accuracy=float(balanced_accuracy_score(y[test],pred)),
                test_accuracy=float(np.mean(y[test]==pred)),
                confusion=confusion_matrix(y[test],pred,labels=classes).tolist(),
                classes=classes.tolist(),n_train=len(train),n_val=len(val),n_test=len(test)),pred

def clustered_interval(correct,groups):
    """Descriptive concept-cluster bootstrap; nine clusters is a limitation."""
    unique=np.unique(groups)
    if len(unique)<2:return None
    means=np.array([correct[groups==g].mean() for g in unique])
    rng=np.random.default_rng(SEED)
    v=means[rng.integers(len(unique),size=(2000,len(unique)))].mean(1)
    return np.quantile(v,[.025,.975]).tolist()

def cka(A,B):
    A=A-A.mean(0);B=B-B.mean(0)
    ga=A@A.T;gb=B@B.T
    return float(np.sum(ga*gb)/max(np.linalg.norm(ga)*np.linalg.norm(gb),1e-30))

def main():
    start=time.monotonic()
    rows=list(map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    feats={x['sample_id']:x for x in map(json.loads,(ROOT/'features_index.jsonl').read_text().splitlines())}
    assert len(rows)==len(feats)==972
    X=np.stack([np.load(feats[r['sample_id']]['feature_path']) for r in rows])
    assert np.isfinite(X).all()
    split=np.array([r['split'] for r in rows]);concept=np.array([r['concept_id'] for r in rows]);mod=np.array([r['modality_id'] for r in rows])
    tr=np.where(split=='train')[0];va=np.where(split=='validation')[0];te=np.where(split=='test')[0]
    outdir=ROOT/'analysis';outdir.mkdir(exist_ok=True)
    allmetrics=[];predfile=(outdir/'predictions.jsonl').open('w')
    def run(name,Z,y,t,v,e,details):
        scores,p=probe(Z,y,t,v,e)
        result=dict(task=name,**details,**scores,
                    concept_cluster_accuracy_ci=clustered_interval(p==y[e],concept[e]))
        allmetrics.append(result)
        predfile.write(json.dumps(dict(task=name,**details,
                      samples=[dict(sample_id=rows[int(i)]['sample_id'],gold=int(y[i]),pred=int(j)) for i,j in zip(e,p)]))+'\n')
        return result
    for layer in range(X.shape[1]):
        layer_metrics_start=len(allmetrics)
        for view in range(2):
            raw=X[:,layer,view,:].astype(np.float32)
            norms=np.linalg.norm(raw,axis=1)
            nuisance=np.array([[feats[r['sample_id']]['input_tokens'],feats[r['sample_id']]['content_tokens'],
                                feats[r['sample_id']]['audio_seconds'],norms[i]] for i,r in enumerate(rows)])
            # Normalize covariates with training-only per-feature scale.
            nuisance=(nuisance-nuisance[tr].mean(0))/np.maximum(nuisance[tr].std(0),1e-6)
            info=dict(layer=layer,view=['anchor','content_mean'][view],normalization='covariates')
            run('modality_nuisance',nuisance,mod,tr,va,te,info)
            for unit in [False,True]:
                Z=raw/np.maximum(norms[:,None],1e-12) if unit else raw
                info=dict(layer=layer,view=['anchor','content_mean'][view],normalization='unit' if unit else 'raw')
                run('modality',Z,mod,tr,va,te,info)
                for a,b in [(0,1),(0,2),(1,2)]:
                    allowed=np.isin(mod,[a,b])
                    run('modality_pairwise',Z,mod,tr[allowed[tr]],va[allowed[va]],te[allowed[te]],
                        dict(info,modality_a=a,modality_b=b))
                run('concept_all',Z,concept,tr,va,te,info)
                for src in range(3):
                    for target in range(3):
                        run('concept_transfer',Z,concept,tr[mod[tr]==src],va[mod[va]==src],te[mod[te]==target],
                            dict(info,source_modality=src,target_modality=target))
                if layer in sorted(set([0,8,16,24,X.shape[1]-2,X.shape[1]-1])) and not unit:
                    for held in range(9):
                        run('modality_unseen_concept',Z,mod,tr[concept[tr]!=held],va[concept[va]!=held],
                            te[concept[te]==held],dict(info,held_out_concept=held))
                # Random label controls retain class frequencies; train/val/test independently permuted.
                if layer in sorted(set([0,8,16,24,X.shape[1]-2,X.shape[1]-1])) and not unit:
                    rng=np.random.default_rng(SEED)
                    for label,y in [('modality',mod),('concept',concept)]:
                        yp=y.copy()
                        for indexes in [tr,va,te]:yp[indexes]=rng.permutation(yp[indexes])
                        run(label+'_permuted',Z,yp,tr,va,te,info)
        (outdir/f'layer_{layer:02d}.json').write_text(json.dumps(allmetrics[layer_metrics_start:],indent=2)+'\n')
        print('analyzed layer',layer,'/',X.shape[1]-1,'elapsed',round(time.monotonic()-start),flush=True)
    predfile.close()
    (outdir/'metrics.json').write_text(json.dumps(allmetrics,indent=2)+'\n')
    # Class-centroid geometry: nine points, not an assertion of instance correspondence.
    geom=[];rng=np.random.default_rng(SEED)
    for layer in range(X.shape[1]):
        for view in range(2):
            centroids=[]
            for m in range(3):
                centroids.append(np.stack([X[(split=='test')&(mod==m)&(concept==c),layer,view,:].astype(np.float32).mean(0) for c in range(9)]))
            for a,b in [(0,1),(0,2),(1,2)]:
                A=centroids[a];B=centroids[b];actual=cka(A,B)
                null=np.array([cka(A,B[rng.permutation(9)]) for _ in range(199)])
                geom.append(dict(layer=layer,view=['anchor','content_mean'][view],a=a,b=b,
                    class_centroid_cka=actual,permuted_null_mean=float(null.mean()),
                    permutation_p=float((1+np.sum(null>=actual))/200)))
    (outdir/'class_geometry.json').write_text(json.dumps(geom,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for view,ax in zip(['anchor','content_mean'],axs):
        for task in ['modality','concept_all','modality_nuisance']:
            select=[r for r in allmetrics if r['task']==task and r['view']==view and r['normalization']==('covariates' if task=='modality_nuisance' else 'raw')]
            ax.plot([r['layer'] for r in select],[r['test_balanced_accuracy'] for r in select],label=task)
        ax.set(title=view,xlabel=f'Layer (0=merged input, {X.shape[1]-1}=norm)',ylabel='Test balanced accuracy',ylim=(0,1.03));ax.legend()
    fig.savefig(outdir/'probe_curves.png',dpi=180);fig.savefig(outdir/'probe_curves.pdf');plt.close(fig)
    meta=dict(status='complete',count=len(rows),metric_rows=len(allmetrics),seed=SEED,
              elapsed_seconds=round(time.monotonic()-start,1),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              alpha_grid=ALPHAS,selection='alpha uses validation; all layer curves retained; no best-test-layer claim',
              note='Nine concept clusters; generalization scope limited. No state or pretrained weights modified.')
    (outdir/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)

if __name__=='__main__':main()
