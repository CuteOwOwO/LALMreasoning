"""Recover an eight-way task posterior from seven orthogonal binary readouts."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import hadamard
from scipy.optimize import minimize_scalar
from scipy.special import expit,softmax
from sklearn.linear_model import LogisticRegression
import sklearn

HERE=Path(__file__).resolve().parent
V36=next(HERE.parent.glob("v036_*"))
V46=next(HERE.parent.glob("v046_*"))
V6=next(HERE.parent.glob("v006_*"))
sys.path[:0]=[str(V46),str(V36)]
from analyze import load,sha
from tasks import PAIRS
MODES=("sound","text","tts")


def simplex(vec):
    sorted_p=np.sort(vec,axis=-1)[...,::-1]
    rank=np.arange(1,vec.shape[-1]+1)
    cumulative=(sorted_p.cumsum(axis=-1)-1)/rank
    rho=(sorted_p>cumulative).sum(axis=-1)-1
    return np.maximum(vec-np.take_along_axis(cumulative,rho[...,None],axis=-1),0)


def fit(x,y,with_prob=False):
    model=LogisticRegression(C=1.,solver="lbfgs",max_iter=500,random_state=20261210)
    model.fit(x,y)
    return model


def main():
    data,concepts,model=load(V6)
    animals=[c for p in PAIRS for c in p]
    z=data[:,[concepts.index(a) for a in animals]]
    z=z-z[:,:,:18].mean(axis=(1,2),keepdims=True)
    z=z/np.sqrt(np.mean(z[:,:,:18]**2))
    h=hadamard(8)
    report=dict(model=model,seed=20261210,animals=animals,matrix=h.tolist(),sklearn=sklearn.__version__,
                hashes={str(p):sha(p) for p in [Path(__file__),HERE/"protocol.md",V6/"features_index.jsonl",V36/"analyze.py"]},
                schemes={})
    for scheme,ms in (("pooled",[0,1,2]),("text_transfer",[1])):
        train=z[ms,:,:18].reshape(-1,4096)
        y=np.tile(np.repeat(np.arange(8),18),len(ms))
        allx=z.reshape(-1,4096)
        margins=np.empty((3,8,36,8))
        margins[...,0]=1
        for j in range(1,8):
            probe=fit(train,h[j,y]>0)
            d=probe.decision_function(allx).reshape(3,8,36)
            yd=h[j][None,:,None]
            cal=(d[:,:,18:24]*yd).ravel()
            t=np.exp(minimize_scalar(lambda v:np.logaddexp(0,-cal/np.exp(v)).mean(),
                                      method="bounded",bounds=(-3,4)).x)
            margins[...,j]=2*expit(d/t)-1
        p=margins@h/8
        q=simplex(p)
        assert abs(q.sum(axis=-1)-1).max()<1e-10
        multiclass=fit(train,y).predict(allx).reshape(3,8,36)
        true=np.arange(8)[:,None]
        modes={}
        for j,m in enumerate(MODES):
            mtest=margins[j,:,24:,1:]
            brier=np.mean(((mtest-h[1:].T[:,None,:])/2)**2)
            modes[m]=dict(reconstructed=int((q[j,:,24:].argmax(-1)==true).sum()),
                          multiclass=int((multiclass[j,:,24:]==true).sum()),
                          mean_projection_norm=float(np.linalg.norm((p-q)[j,:,24:],axis=-1).mean()),
                          brier=float(brier))
        compare={}
        for a,b in ((0,1),(0,2),(1,2)):
            s,t=q[a,:,24:],q[b,:,24:]
            tv=abs(s-t).sum(-1)/2
            v0=np.take_along_axis(s,np.broadcast_to(true[:,None],(8,12,1)),axis=-1)[...,0]
            v1=np.take_along_axis(t,np.broadcast_to(true[:,None],(8,12,1)),axis=-1)[...,0]
            compare[f"{MODES[a]}/{MODES[b]}"]=dict(median_tv=float(np.median(tv)),near=int(((tv<=.05)&(v0>=.75)&(v1>=.75)).sum()))
        report["schemes"][scheme]=dict(modes=modes,compare=compare,probabilities=q[:,:,24:].tolist())
        print(scheme,modes,compare)
    (HERE/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    main()
