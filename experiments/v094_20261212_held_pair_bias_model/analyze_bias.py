"""Leave entire v093 class pairs out when fitting output-score models."""
from pathlib import Path
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v086_*"))))
from analyze import load, cluster

MODELS={"position_and_option":(0,2,3), "additive":(0,1,2,3), "interactions":tuple(range(8))}


def design(r):
    event=2*r["gold"]-1
    suffix=2*r["reverse"]-1
    # Canonical index 1 is last when reverse=0.
    option=-suffix
    last=r["gold"] if r["position"]==1 else 1-r["gold"]
    table=2*last-1
    return [1,event,table,option,event*table,event*option,table*option,event*table*option]


def main():
    d,_,rows=load(93)
    names=sorted({r["name_set"] for r in rows})
    pairs=sorted({r["pair"] for r in rows})
    out={}
    for group in names:
        selected=[r for r in rows if r["name_set"]==group]
        x=np.array([design(r) for r in selected])
        y=np.array([r["logits"][1]-r["logits"][0] for r in selected])
        pair_ids=np.array([r["pair"] for r in selected])
        gold=np.array([r["gold"] for r in selected])
        positions=np.array([r["position"] for r in selected])
        reversals=np.array([r["reverse"] for r in selected])
        direction=2*gold-1

        def acc(v):
            return np.where(v*direction>0,1.,np.where(v==0,.5,0.))

        def gaps(v):
            a=acc(v)
            return [float(a[(positions==1)&(reversals==r)].mean()-a[(positions==0)&(reversals==r)].mean())
                    for r in (0,1)]

        metrics={}
        for model,columns in MODELS.items():
            xx=x[:,columns]
            pred=np.empty_like(y)
            for k in pairs:
                test=pair_ids==k
                train=~test
                w=np.linalg.lstsq(xx[train],y[train],rcond=None)[0]
                pred[test]=xx[test]@w
            error=(pred-y)**2
            estimated_sign=np.sign(np.where(np.isclose(pred,0.,atol=1e-10),0.,pred))
            metrics[model]=dict(mse=cluster({k:float(error[pair_ids==k].mean()) for k in pairs}),
                         decision_agreement=cluster({k:float((estimated_sign[pair_ids==k]==np.sign(y[pair_ids==k])).mean())
                                                    for k in pairs}),
                         predicted_gap=gaps(pred),observed_gap=gaps(y),
                         full_data_coefficients=np.linalg.lstsq(xx,y,rcond=None)[0].tolist())
        out[group]=metrics
    report=dict(feature_order=["intercept","event","rule_last","option_last","event_rule","event_option","rule_option","all"],
                models=MODELS,held_pair_results=out)
    output=json.dumps(report,indent=2,allow_nan=False)+"\n"
    path=HERE/"summary.json"
    if path.exists():
        assert path.read_text()==output
    else:
        path.write_text(output)
    print(json.dumps({k:{m:(v["mse"]["mean"],v["decision_agreement"]["mean"]) for m,v in fits.items()}
                      for k,fits in out.items()},indent=2))

if __name__=="__main__":
    main()
