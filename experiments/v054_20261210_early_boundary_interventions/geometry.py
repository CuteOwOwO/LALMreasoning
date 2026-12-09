"""Intersect equal-readout affine fibers with a calibrated text ellipsoid."""
import json
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
V36=next(HERE.parent.glob("v036_*"))
V46=next(HERE.parent.glob("v046_*"))
V6=next(HERE.parent.glob("v006_*"))
sys.path[:0]=[str(V36),str(V46)]
from analyze import sha,width
from tasks import PAIRS

SEED=20261210


def solve(y, basis, r):
    component=basis@(basis.T@y)
    free=y-component
    limit=r**2-np.dot(component,component)
    if limit<0:
        return None
    length=np.linalg.norm(free)
    return component+free*min(1,np.sqrt(limit)/max(length,1e-12))


def load_layer(layer):
    concepts=json.loads((V6/"config.json").read_text())["concepts"]
    concepts=sorted(concepts)
    data=np.empty((3,9,36,4096))
    for row in map(json.loads,(V6/"features_index.jsonl").read_text().splitlines()):
        a,i,m=row["sample_id"].split("_")
        p=Path(row["feature_path"])
        assert sha(p)==row["feature_sha256"]
        data[("sound","text","tts").index(m),concepts.index(a),int(i)]=np.load(p)[layer,0]
    return data,concepts,json.loads((V6/"config.json").read_text())["model"]


def main(layer):
    source=Path(__file__).resolve().parent
    dest=source/f"block_{layer}"
    dest.mkdir(exist_ok=True)
    data,concepts,model=load_layer(layer)
    txt=data[1,:,:18]
    center=txt.mean(axis=1)
    scale=width(txt-center[:,None])
    coords=(data-center[None,:,None,:])/scale
    global_dist=np.stack([np.linalg.norm((data-c)/scale,axis=-1) for c in center]).min(0)
    radius=float(global_dist[1,:,18:30].max())
    rng=np.random.default_rng(SEED)
    rows=[]
    assets={}
    for pair in PAIRS[:2]:
        idx=[concepts.index(a) for a in pair]
        classifiers=[]
        for mode in range(3):
            train=data[mode,idx,:18].reshape(36,-1)
            x=(train-train.mean(axis=0))/5
            y=np.repeat([0,1],18)
            l=LogisticRegression(C=1,solver="liblinear",random_state=SEED)
            l.fit(x,y)
            classifiers.append(l.coef_[0]/5)
        w=np.stack(classifiers,axis=1)
        u,s,_=np.linalg.svd(w*scale[:,None],full_matrices=False)
        basis=u[:,s>s[0]*1e-10]
        for im,mode in ((0,"sound"),(2,"tts")):
            for a,j in zip(pair,idx):
                for i in range(33,36):
                    key=f"{a}_{i:02}_{mode}"
                    y=coords[im,j,i]
                    best=solve(y,basis,radius)
                    target=solve(y,basis,.98*radius)
                    row=dict(id=key,source=mode,species=a,radius=radius,
                             original_text_dist=float(global_dist[im,j,i]),feasible=best is not None)
                    rows.append(row)
                    if target is None:
                        continue
                    delta=target-y
                    v=rng.normal(size=len(y))
                    v-=basis@(basis.T@v)
                    v*=np.linalg.norm(delta)/np.linalg.norm(v)
                    z=data[im,j,i]
                    a_new=z+scale*delta
                    a_sham=z+scale*v
                    changes=np.stack([a_new-z,a_sham-z])
                    diff=changes@w
                    assert np.max(np.abs(diff))<1e-8
                    d=[min(np.linalg.norm((x-c)/scale) for c in center) for x in (a_new,a_sham)]
                    row.update(cross=bool(d[0]<=radius<d[1] and global_dist[im,j,i]>radius),
                               target_dist=d[0],sham_dist=d[1],max_margin_delta=float(abs(diff).max()),
                               min_whitened_delta=float(np.linalg.norm(best-y)),
                               actual_whitened_delta=float(np.linalg.norm(delta)),raw_norms=np.linalg.norm(changes,axis=1).tolist())
                    assets[key]=changes.astype(np.float32)
    np.savez_compressed(dest/"deltas.npz",**assets,centers=center.astype(np.float32),scale=scale.astype(np.float32))
    out=dict(seed=SEED,numpy=np.__version__,sklearn=sklearn.__version__,revision=model,radius=radius,layer=layer,points=rows,
             hashes={str(p):sha(p) for p in [Path(__file__),HERE/"protocol.md",dest/"deltas.npz",V6/"features_index.jsonl"]})
    (dest/"geometry.json").write_text(json.dumps(out,indent=2)+"\n")
    for m in ("sound","tts"):
        a=[r for r in rows if r["source"]==m]
        print(m,len(a),sum(r["feasible"] for r in a),sum(r.get("cross",0) for r in a),
              np.median([r["actual_whitened_delta"] for r in a if "actual_whitened_delta" in r]))
if __name__=="__main__":
    for layer in (12,24):
        main(layer)
