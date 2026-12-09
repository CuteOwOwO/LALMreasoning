"""Post-run descriptive audit of the primary matches and numerical tolerances."""
import json
import numpy as np
import match
from score_cloze import score

def main():
    base=match.HERE
    data=match.records()
    rows=json.loads((base/"summary.json").read_text())["groups"]["sound_text"]["rows"]
    conf={p.stem:match.confidence(json.loads(p.read_text())) for p in (match.V31/"records").glob("dog_*.json")}
    full=[]
    for r in rows:
        a,b=r["high"],r["low"]
        full.append(dict(a=a,b=b,max_delta_full=float(abs(conf[a][1]-conf[b][1]).max()),
                         full_a=conf[a][1].tolist(),full_b=conf[b][1].tolist()))
    subsets={}
    for bound in (.05,.02,.01):
        sub=[r for r,t in zip(rows,full) if t["max_delta_full"]<=bound]
        subsets[str(bound)]={"n":len(sub)}
        for split in ("dev","test"):
            for t in ("high","low"):
                if sub:
                    subsets[str(bound)][split+"_"+t]=np.stack([score(data,r[t],split) for r in sub]).mean(axis=(0,2)).tolist()
    checks=json.loads((match.V32/"forward_check.json").read_text())
    out=dict(pairs=full,subsets=subsets,forward_max={k:max(r[k] for r in checks) for k in ("delta","full_delta")})
    (base/"audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(subsets,out["forward_max"])
if __name__=="__main__":
    main()
