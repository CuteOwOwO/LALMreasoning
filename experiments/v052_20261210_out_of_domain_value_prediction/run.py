"""Leave both task and concept pair out when predicting terminal value."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import sklearn

HERE=Path(__file__).resolve().parent
V36=next(HERE.parent.glob("v036_*"))
V46=next(HERE.parent.glob("v046_*"))
sys.path[:0]=[str(V46),str(V36)]
from analyze import load as load_features,sha,width
from tasks import PAIRS
from score import load as load_records


def main():
    data,concepts,model=load_features(next(HERE.parent.glob("v006_*")))
    records=load_records("complete")
    bank=json.loads((V46/"queries.json").read_text())
    txt=data[1,:,:18]
    cent=txt.mean(axis=1)
    scale=width(txt-cent[:,None])
    dist=np.stack([np.linalg.norm((data-c)/scale,axis=-1) for c in cent]).min(0)
    mean=dist[:,:,:18].mean(axis=(1,2))
    sd=dist[:,:,:18].std(axis=(1,2))
    ids=[]
    x=[]
    y=[]
    for j,pair in enumerate(PAIRS):
        for s in pair:
            ci=concepts.index(s)
            correct=pair.index(s)
            for m,mode in enumerate(("sound","text","tts")):
                for i in range(24,36):
                    answers=records[f"{s}_{i:02}_{mode}"]["answers"]
                    concept=[]
                    for key in ("rec0","rec1"):
                        ans=answers[key]
                        concept.extend([ans["logits"][correct]-ans["logits"][1-correct],ans["full"][correct]])
                    base=np.r_[np.eye(3)[m],concept]
                    geom=[dist[m,ci,i],(dist[m,ci,i]-mean[m])/sd[m]]
                    for e in range(4):
                        target=[answers[q["id"]]["selected"][q["gold"][s]] for q in bank[str(j)]
                                if q["family"]=="direct" and q["depth"]==0 and q["ep"]==e]
                        assert len(target)==2
                        x.append(np.r_[base,geom])
                        y.append(np.mean(target))
                        ids.append((j,e,m))
    x,y,ids=np.asarray(x),np.asarray(y),np.asarray(ids)
    predicted=np.full((2,len(y)),np.nan)
    folds=[]
    for a,b in itertools.product(range(4),repeat=2):
        training=(ids[:,0]!=a)&(ids[:,1]!=b)
        test=(ids[:,0]==a)&(ids[:,1]==b)
        for j,dst in enumerate((slice(7),slice(None))):
            normalizer=StandardScaler().fit(x[training,dst])
            reg=Ridge(alpha=10).fit(normalizer.transform(x[training,dst]),y[training])
            predicted[j,test]=reg.predict(normalizer.transform(x[test,dst])).clip(0,1)
        folds.append(dict(pair=a,episode=b,mse=((predicted[:,test]-y[test])**2).mean(axis=1).tolist()))
    assert np.isfinite(predicted).all()
    error=(predicted-y)**2
    summary=dict(model=model,n=len(y),sklearn=sklearn.__version__,numpy=np.__version__,folds=folds,
                 geometry_wins=sum(f["mse"][1]<f["mse"][0] for f in folds),
                 total=error.mean(axis=1).tolist(),
                 by_mode={m:error[:,ids[:,2]==i].mean(axis=1).tolist()
                          for i,m in enumerate(("sound","text","tts"))},
                 hashes={str(p):sha(p) for p in [Path(__file__),HERE/"protocol.md",V46/"complete.json",V46/"queries.json"]})
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary["geometry_wins"],summary["total"],summary["by_mode"])
if __name__=="__main__":
    main()
