"""Check frozen text controls under raw and antisymmetric decision rules."""
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v046_*"))))
from tasks import PAIRS,DEPTHS


def score(m):
    return float(m>0)+.5*(m==0)


def main():
    from hashlib import sha256
    checks=json.loads((HERE/"complete.json").read_text())["records"]
    queries=json.loads((HERE/"queries.json").read_text())
    records={}
    for name,digest in checks.items():
        raw=(HERE/"records"/name).read_bytes()
        assert sha256(raw).hexdigest()==digest
        record=json.loads(raw)
        records[record["id"]]=record
    out={}
    for i,pair in enumerate(PAIRS):
        qs=queries[str(i)]
        for style in ("choice","hypothesis"):
            mapping={(q["ep"],q["swap"],q["depth"],q["inverse"]):q for q in qs if q["style"]==style}
            def margin(rec,ep,sw,d,v):
                q=mapping[ep,sw,d,v]
                a,b=rec["answers"][q["id"]]["logits"]
                return a-b
            def sym(rec,ep,sw,d):
                return (margin(rec,ep,sw,d,0)-margin(rec,ep,sw,d,1))/2
            bl=[records[f"{i}_blank_{j}"] for j in (0,1)]
            out.setdefault(style,{})
            for a in pair:
                accum=defaultdict(list)
                for j in range(3):
                    r=records[f"{i}_{a}_{j}"]
                    for ep in range(4):
                        for d in DEPTHS:
                            values=[]
                            for sw in (0,1):
                                gold=mapping[ep,sw,d,0]["gold"][a]
                                s=(-1)**gold
                                raw=[score(margin(r,ep,sw,d,v)*s*(-1)**v) for v in (0,1)]
                                x=sym(r,ep,sw,d)
                                y=np.mean([sym(b,ep,sw,d) for b in bl])
                                accum[d,"raw"].extend(raw)
                                accum[d,"order_corrected"].append(score(x*s))
                                values.append((x-y)*s)
                            accum[d,"counterfactual"].append(score(np.mean(values)))
                out[style][a]={k:[float(np.mean(accum[d,k])) for d in DEPTHS]
                              for k in ("raw","order_corrected","counterfactual")}
    out["summary"]={m:{k:[min(a[k][d] for a in out[m].values()) for d in range(4)]
                       for k in ("raw","order_corrected","counterfactual")}
                    for m in ("choice","hypothesis")}
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["summary"])
if __name__=="__main__":
    main()
