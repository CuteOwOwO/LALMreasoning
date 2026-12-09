import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
V31=next(HERE.parent.glob("v031_*"))
V32=next(HERE.parent.glob("v032_*"))
sys.path[:0]=[str(V31),str(V32)]
from analyze import confidence,eligible_dist
from score_cloze import compare,records,sha

def main():
    conf={}
    for p in sorted((V31/"records").glob("dog_*.json")):
        conf[p.stem]=confidence(json.loads(p.read_text()))
    assert len(conf)==96
    metadata={}
    for left,right in itertools.combinations(("sound","text","tts"),2):
        x=sorted(k for k in conf if k.endswith("_"+left))
        y=sorted(k for k in conf if k.endswith("_"+right))
        # Every admissible cost is at most one. A skipped edge costs more
        # than all admissible edges in a full assignment combined.
        cost=np.full((len(x),len(y)+len(x)),1000.)
        cost[:,len(y):]=100.
        for i,a in enumerate(x):
            for j,b in enumerate(y):
                d=eligible_dist(conf[a],conf[b])
                if d is not None:
                    cost[i,j]=d
        ii,jj=linear_sum_assignment(cost)
        edges=[(float(cost[i,j]),x[i],y[j]) for i,j in zip(ii,jj) if j<len(y)]
        assert all(d<=1 for d,_,_ in edges)
        metadata[left+"_"+right]=dict(edges=edges,eligible_edges=int((cost<=1).sum()))
    (HERE/"matching.json").write_text(json.dumps(metadata,indent=2)+"\n")
    data=records()
    out=dict(groups={},scipy=scipy_version, hashes={str(p):sha(p) for p in [V31/"complete.json",V32/"complete.json",V31/"analyze.py",V32/"score_cloze.py",Path(__file__),HERE/"protocol.md",HERE/"matching.json"]})
    for k,m in metadata.items():
        out["groups"][k]=v=compare(m["edges"],data)
        print(k,v["n"],v["prefer"],[(t,v[t]["high"],v[t]["low"],v[t]["interval"]["joint"],v[t]["fixed_mode"]) for t in ("cal","raw")])
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    main()
