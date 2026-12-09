#!/usr/bin/env python3
"""Preplanned training-only modality mean control; no neural updates."""
import json,time
from pathlib import Path
import numpy as np
from analyze import probe

ROOT=Path(__file__).resolve().parent

def main():
    start=time.monotonic()
    rows=list(map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    f={r['sample_id']:r for r in map(json.loads,(ROOT/'features_index.jsonl').read_text().splitlines())}
    X=np.stack([np.load(f[r['sample_id']]['feature_path']) for r in rows])
    split=np.array([r['split'] for r in rows]);mod=np.array([r['modality_id'] for r in rows]);c=np.array([r['concept_id'] for r in rows])
    tr=np.where(split=='train')[0];va=np.where(split=='validation')[0];te=np.where(split=='test')[0]
    metrics=[];means=np.zeros((X.shape[1],2,3,X.shape[-1]),dtype=np.float32)
    for layer in range(X.shape[1]):
        for view in range(2):
            Z=X[:,layer,view,:].astype(np.float32)
            for m in range(3):means[layer,view,m]=Z[tr[mod[tr]==m]].mean(0)
            Z=Z-means[layer,view,mod]
            for source in range(3):
                for target in range(3):
                    score,_=probe(Z,c,tr[mod[tr]==source],va[mod[va]==source],te[mod[te]==target])
                    metrics.append(dict(layer=layer,view=['anchor','content_mean'][view],source_modality=source,
                                        target_modality=target,normalization='training_modality_mean_removed',**score))
        print('centered transfer layer',layer,'elapsed',round(time.monotonic()-start),flush=True)
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    (out/'centered_transfer.json').write_text(json.dumps(metrics,indent=2)+'\n')
    np.save(out/'training_modality_means.npy',means)
    (out/'centering_metadata.json').write_text(json.dumps(dict(status='complete',n_train=len(tr),
        normalization='subtract per-modality training mean, no test statistics',elapsed_seconds=round(time.monotonic()-start,1),
        note='Does not erase all modality information; diagnostic coordinate centering only.'),indent=2)+'\n')

if __name__=='__main__':main()
