from pathlib import Path
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
V6=next(HERE.parent.glob("v006_*"))
V36=next(HERE.parent.glob("v036_*"))
V37=next(HERE.parent.glob("v037_*"))
sys.path[:0]=[str(V36),str(V37)]
from analyze import load,sha,width
from run_helper import distances


def main():
    data,concepts,model=load(V6)
    report=dict(model=model,numpy=np.__version__,source={},hashes={str(p):sha(p) for p in
        [Path(__file__),HERE/"run_helper.py",HERE/"protocol.md",V6/"features_index.jsonl",V36/"analyze.py"]})
    for source,mi in (("sound",0),("tts",2)):
        x=data[mi]
        t=data[1]
        details=[]
        for o,label in enumerate(concepts):
            known=np.array([k for k in range(len(concepts)) if k!=o])
            xf=x[known,:18]
            tf=t[known,:18]
            xm=xf.mean((0,1))
            tm=tf.mean((0,1))
            centers=xf.mean(1)
            scale=width(xf-centers[:,None,:])
            work=x[:,18:]
            own=np.sum(((work[:,:,None,:]-centers[None,None,:,:])/scale)**2,axis=-1).min(-1)
            text_dist=distances(work-xm,tf-tm)
            nearest=text_dist.min(-1)
            predicts=known[text_dist.argmin(-1)]
            tests={}
            thresholds={}
            for key,score in [("same_source",own),("text",nearest)]:
                thresholds[key]=float(np.quantile(score[known,:12],.9,method="higher"))
                tests[key]=score[:,12:]<=thresholds[key]
            tests["both"]=tests["same_source"] & tests["text"]
            details.append(dict(held=label,thresholds=thresholds,methods={
                key:dict(accept_known=int(accept[known].sum()),reject_unknown=int((~accept[o]).sum()),
                         accept_correct=int((accept[known]&(predicts[known,12:]==known[:,None])).sum()))
                for key,accept in tests.items()}))
        report["source"][source]=details
        print(source,{key:{m:sum(r["methods"][key][m] for r in details) for m in details[0]["methods"][key]}
                      for key in details[0]["methods"]})
    (HERE/"summary.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
