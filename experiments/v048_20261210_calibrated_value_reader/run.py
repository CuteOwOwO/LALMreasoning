"""Cross-fit calibrated concept beliefs and transport them through known transitions."""
import json
from pathlib import Path
import sys

import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
V6=next(HERE.parent.glob("v006_*"))
V46=next(HERE.parent.glob("v046_*"))
sys.path.insert(0,str(V46))
from tasks import PAIRS,DEPTHS,bank

LAYERS=(6,12,18,24,31)
MODES=("sound","text","tts")
FIT=slice(0,18)
CAL=slice(18,24)
TEST=slice(24,36)


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load():
    idx={r["sample_id"]:r for r in map(json.loads,(V6/"features_index.jsonl").read_text().splitlines())}
    def sample(a,m,i):
        r=idx[f"{a}_{i:02}_{m}"]
        assert r["feature_sha256"]==sha(r["feature_path"])
        return np.load(r["feature_path"])[LAYERS,:, :][:,0,:]
    return {p:np.array([[[sample(a,m,i) for i in range(36)] for a in p] for m in MODES],dtype=np.float32)
            for p in PAIRS}


def score(loss_logits):
    return np.mean(np.logaddexp(0,-loss_logits))


def evaluate(p,z):
    for layer, block in zip(LAYERS,np.moveaxis(z,3,0)):
        center=block[:,:,FIT,:].mean(axis=(1,2),keepdims=True)
        x=block-center
        scale=np.sqrt(np.mean(x[:,:,FIT,:]**2))
        x=x/scale
        y=np.repeat(np.arange(2),18)
        for scheme in ("same","pooled","text_transfer"):
            for k,m in enumerate(MODES):
                idx={"same":[k],"pooled":[0,1,2],"text_transfer":[1]}[scheme]
                xtr=x[idx,:,FIT,:].reshape(-1,x.shape[-1])
                model=LogisticRegression(C=1,solver="liblinear",max_iter=500,random_state=20261210)
                model.fit(xtr,np.tile(y,len(idx)))
                h=x[k].reshape(-1,x.shape[-1])
                logits=model.decision_function(h).reshape(2,36)
                signed=logits*np.array([[-1],[1]])
                temp=minimize_scalar(lambda t:score(signed[:,CAL]/np.exp(t)),bounds=(-3,4),method="bounded").x
                prob=expit(signed[:,TEST]/np.exp(temp))
                yield dict(pair=p,mode=m,layer=layer,scheme=scheme,beta=float(np.exp(-temp)),
                           probabilities=prob.tolist(),hits=int((signed[:,TEST]>0).sum()),
                           nll=float(score(signed[:,TEST]/np.exp(temp))),mass=float(prob.mean()))


def main():
    data=load()
    rows=[r for p,z in data.items() for r in evaluate(p,z)]
    programs={p:[q for q in bank(p) if q["family"]=="direct"] for p in PAIRS}
    for r in rows:
        p=tuple(r["pair"])
        posterior=np.asarray(r["probabilities"])
        value=[]
        for d in DEPTHS:
            values=[]
            for q in programs[p]:
                if q["depth"]!=d:
                    continue
                for i,a in enumerate(p):
                    values.append(np.ones(12) if q["gold"][a]==q["gold"][p[1-i]] else posterior[i])
            value.append(float(np.mean(values)))
        assert max(value)-min(value)<1e-12
        r["bellman_mass"]=value
    summary={}
    for scheme in ("same","pooled","text_transfer"):
        summary[scheme]={}
        for m in MODES:
            subset=[r for r in rows if r["scheme"]==scheme and r["mode"]==m and r["layer"]==31]
            summary[scheme][m]=dict(hits=sum(r["hits"] for r in subset),
                                  nll=float(np.mean([r["nll"] for r in subset])),
                                  bellman_mass=float(np.mean([r["bellman_mass"][0] for r in subset])))
    report=dict(model=json.loads((V6/"config.json").read_text())["model"],numpy=np.__version__,
                scipy=scipy.__version__,sklearn=sklearn.__version__,
                hashes={str(p):sha(p) for p in [Path(__file__),HERE/"protocol.md",V6/"features_index.jsonl",V46/"tasks.py"]},
                rows=rows,summary=summary)
    (HERE/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(summary)

if __name__=="__main__":
    main()
