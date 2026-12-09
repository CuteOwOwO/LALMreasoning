import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
V41=next(HERE.parent.glob("v041_*"))
V38=next(HERE.parent.glob("v038_*"))
sys.path.insert(0,str(V38))
from hashlib import sha256

MODES=("sound","text","tts")


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def conf(record):
    index=0 if record["concept"]=="dog" else 2
    a=[record["answers"][f"rec{i}"] for i in range(2)]
    return np.array([[r["selected"][index],r["full"][index],
                      r["logits"][index]-np.logaddexp.reduce([f for i,f in enumerate(r["logits"]) if i!=index])]
                     for r in a])


def paired(data,left,right):
    a=np.stack([conf(data[k]) for k in left])
    b=np.stack([conf(data[k]) for k in right])
    d=np.abs(a[:,None]-b[None,:]).max(axis=2)
    near=(d<=np.array([.05,.05,1])).all(axis=2)
    near&=(a[:,:,0].min(axis=1)[:,None]>=.75) & (b[:,:,0].min(axis=1)[None,:]>=.75)
    cost=np.where(near,d[:,:,2],1000.)
    cost=np.concatenate([cost,np.full((len(left),len(left)),100.)],axis=1)
    ix,jx=linear_sum_assignment(cost)
    return [(left[i],right[j],d[i,j].tolist()) for i,j in zip(ix,jx) if j<len(right) and near[i,j]]


def main():
    base=json.loads((V41/"runtime.json").read_text())
    hashes=json.loads((V41/"complete.json").read_text())["records"]
    records={}
    for name,digest in hashes.items():
        path=V41/"records"/name
        assert hash_file(path)==digest
        rec=json.loads(path.read_text())
        records[rec["id"]]=rec
    query=[q for q in json.loads((V41/"queries.json").read_text()) if q["step"]==1]
    assert len(query)==8
    def scores(k):
        r=records[k]
        p=np.array([r["answers"][q["id"]]["selected"][q["dog"]^(r["concept"]=="cow")] for q in query])
        return ((p>.5)+.5*(p==.5)).reshape(4,2)
    out=dict(model=base["model"],seed=20261210,numpy=np.__version__,
             hashes={p.name:hash_file(p) for p in (V41/"complete.json",V41/"queries.json",Path(__file__),HERE/"protocol.md")},
             modes={})
    for a,b in itertools.combinations(MODES,2):
        edges=[]
        for animal in ("dog","cow"):
            edges+=paired(records,[f"{animal}_{i:02}_{a}" for i in range(20,36)],
                          [f"{animal}_{i:02}_{b}" for i in range(20,36)])
        group=dict(n=len(edges),pairs=edges,dogs=sum(x.startswith("dog_") for x,_,_ in edges))
        out["modes"][f"{a}/{b}"]=group
        if not edges:
            continue
        s,t=[[scores(edge[i]) for edge in edges] for i in range(2)]
        d=(np.array(t)-np.array(s)).mean(axis=2)
        rng=np.random.default_rng(20261210)
        i=rng.integers(len(edges),size=(10000,len(edges)))
        j=rng.integers(4,size=(10000,4))
        group.update(rate=[float(np.mean(x)) for x in (s,t)],
                     swap_success=[float(np.prod(x,axis=2).mean()) for x in (s,t)],
                     interval_second_minus_first=np.quantile(d[i[:,:,None],j[:,None,:]].mean(axis=(1,2)),[.025,.975]).tolist())
        print(a,b,{k:v for k,v in group.items() if k!="pairs"})
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
