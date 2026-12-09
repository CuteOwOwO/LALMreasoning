"""Use recorded downstream distributions and actual patch distances."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
V46=next(HERE.parent.glob("v046_*"))
sys.path.insert(0,str(V46))
from tasks import PAIRS


def main():
    checks=json.loads((HERE/"complete.json").read_text())["records"]
    records=[]
    for name,digest in checks.items():
        p=HERE/"records"/name
        raw=p.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        records.append(json.loads(raw))
    qs=json.loads((V46/"queries.json").read_text())
    groups={}
    for source in ("sound","tts"):
        rows=[r for r in records if r["source"]==source]
        arms=("baseline","toward","random")
        pos=np.array([[(np.mean([v for p in r["positions"] if p["arm"]==m for v in p["inside"]]),
                       np.mean([v for p in r["positions"] if p["arm"]==m for v in p["distances"]])) for m in arms] for r in rows])
        outcomes=[]
        for r in rows:
            a=r["concept"]
            i,pair=next((i,p) for i,p in enumerate(PAIRS) if a in p)
            mapping={q["id"]:q for q in qs[str(i)]}
            vals=[]
            for arm in arms:
                x=r["answers"][arm]
                rec=[x[f"rec{k}"]["selected"][pair.index(a)] for k in (0,1)]
                recfull=[x[f"rec{k}"]["full"][pair.index(a)] for k in (0,1)]
                evals=[]
                for d in (0,1):
                    q=[v["selected"][mapping[k]["gold"][a]] for k,v in x.items()
                       if mapping[k].get("depth",-1)==d]
                    evals.extend([np.mean(q),np.mean([float(p>.5)+.5*(p==.5) for p in q])])
                vals.append(rec+recfull+evals)
            outcomes.append(vals)
        x=np.asarray(outcomes)
        rng=np.random.default_rng(20261210)
        idx=rng.integers(len(x),size=(10000,len(x)))
        ci={m:np.quantile((x[:,1]-x[:,k])[idx].mean(axis=1),[.025,.975],axis=0).tolist()
            for m,k in (("baseline",0),("random",2))}
        within={}
        for a in sorted({r["concept"] for r in rows}):
            subset=x[[r["concept"]==a for r in rows]]
            within[a]=(subset[:,1,5,None]-subset[:,[0,2],5]).mean(axis=0).tolist()
        groups[source]=dict(n=len(rows),geometry=pos.mean(axis=0).tolist(),means=x.mean(axis=0).tolist(),
                            toward_minus=ci,by_animal_hit0=within)
    out=dict(geometry=["inside","distance"],arms=arms,metrics=["rec0","rec1","rec0_full","rec1_full","step0_mass",
             "step0_hit","step1_mass","step1_hit"],groups=groups,seed=20261210,numpy=np.__version__)
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    for s,x in groups.items():
        print(s,(x["n"],x["geometry"],x["means"],x["toward_minus"]))

if __name__=="__main__":
    main()
