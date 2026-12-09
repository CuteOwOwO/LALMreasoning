#!/usr/bin/env python3
"""Export validation-selected linear probes and verify saved predictions."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

if __name__=='__main__':
    rows=list(map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    f={r['sample_id']:r for r in map(json.loads,(ROOT/'features_index.jsonl').read_text().splitlines())}
    features=np.stack([np.load(f[r['sample_id']]['feature_path']) for r in rows])
    selected=json.loads((ROOT/'analysis/validation_selected_layers.json').read_text())
    metrics=json.loads((ROOT/'analysis/metrics.json').read_text())
    predictions=list(map(json.loads,(ROOT/'analysis/predictions.jsonl').read_text().splitlines()))
    train=np.array([i for i,r in enumerate(rows) if r['split']=='train'])
    test=np.array([i for i,r in enumerate(rows) if r['split']=='test'])
    index={r['sample_id']:i for i,r in enumerate(rows)};records=[]
    for view,layer in selected.items():
        X=features[:,layer,['anchor','content_mean'].index(view),:].astype(np.float64)
        mean=X[train].mean(0);A=X[train]-mean;scale=max(float(np.sqrt(np.mean(np.sum(A*A,axis=1)))),1e-10);A/=scale
        eig,U=np.linalg.eigh(A@A.T);eig=np.maximum(eig,0)
        for task,key in [('concept_all','concept_id'),('modality','modality_id')]:
            metric=next(r for r in metrics if r['task']==task and r['layer']==layer and r['view']==view and r['normalization']=='raw')
            y=np.array([r[key] for r in rows]);classes=np.unique(y[train]);Y=(y[train,None]==classes[None,:]).astype(float);prior=Y.mean(0)
            dual=U@((U.T@(Y-prior))/(eig[:,None]+metric['alpha']))
            W=(A.T@dual)/scale;bias=prior-mean@W
            saved=next(r for r in predictions if r['task']==task and r['layer']==layer and r['view']==view and r['normalization']=='raw')
            ids=np.array([index[r['sample_id']] for r in saved['samples']]);expected=np.array([r['pred'] for r in saved['samples']])
            pred=classes[np.argmax(X[ids]@W+bias,axis=1)];assert np.array_equal(pred,expected)
            dst=ROOT/'analysis'/f'selected_{task}_{view}_L{layer}.npz'
            np.savez(dst,weights=W,bias=bias,classes=classes,alpha=metric['alpha'],training_mean=mean,training_scale=scale)
            records.append(dict(file=dst.name,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
                 task=task,view=view,layer=layer,alpha=metric['alpha'],test_prediction_parity=True,
                 application='classes[argmax(raw_float_hidden @ weights + bias)]'))
    (ROOT/'analysis/selected_probe_exports.json').write_text(json.dumps(records,indent=2)+'\n')
    print('Exported four probes, all saved test predictions reproduced exactly')
