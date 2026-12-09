import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SEED=20261210
MODES=("sound","text","tts")


def main():
    from hashlib import sha256
    hashes=json.loads((HERE/"complete.json").read_text())["records"]
    records={}
    for name,digest in hashes.items():
        raw=(HERE/"records"/name).read_bytes()
        assert sha256(raw).hexdigest()==digest
        row=json.loads(raw)
        records[row["id"]]=row
    queries=[q for q in json.loads((HERE/"queries.json").read_text()) if q["step"]]
    groups=sorted({q["group"] for q in queries})
    ix={(q["group"],q["swap1"],q["swap2"],q["step"]):q["id"] for q in queries}
    def margin(rec_id, q):
        a,b=records[rec_id]["answers"][q["id"]]["logits"]
        return a-b
    def subject(k, species, adjusted=False):
        mapped={}
        for q in queries:
            expected=q["dog"]^(species=="cow")
            val=margin(k,q)
            if adjusted:
                val-=(margin("blank_0",q)+margin("blank_1",q))/2
            mapped[q["id"]]=float(val*(1-2*expected)>0)+.5*(val==0)
        scalar=[np.mean([mapped[q["id"]] for q in queries if q["step"]==step]) for step in (1,2)]
        for step,axis in ((1,1),(2,1),(2,2)):
            comps=[]
            for g in groups:
                for v in (range(1) if step==1 else range(2)):
                    patterns=[(x,v) if axis==1 else (v,x) for x in (0,1)]
                    comps.append(np.prod([mapped[ix[g,a,b,step]] for a,b in patterns]))
            scalar.append(np.mean(comps))
        return np.array(scalar)
    def conf(k,sp):
        animal=0 if sp=="dog" else 2
        items=[records[k]["answers"][f"rec{i}"] for i in (0,1)]
        return np.array([[rec["selected"][animal],rec["full"][animal],
                         rec["logits"][animal]-np.logaddexp.reduce([v for i,v in enumerate(rec["logits"]) if i!=animal])]
                         for rec in items])
    pairs=list(itertools.product(("dog","cow"),range(20,36)))
    controls={sp:np.mean([subject(f"{sp}_{i}",sp) for i in (0,1)],axis=0).tolist() for sp in ("dog","cow")}
    blank=np.mean([subject(f"blank_{i}",sp) for sp in ("dog","cow") for i in (0,1)],axis=0).tolist()
    data={}
    recog={}
    for sp,i in pairs:
        ks=[f"{sp}_{i:02}_{m}" for m in MODES]
        data[sp,i]=np.array([subject(k,sp) for k in ks])
        recog[sp,i]=np.array([conf(k,sp) for k in ks])
    outputs=dict(metrics=["step1","step2","swap_rule1_step1","swap_rule1_step2","swap_rule2_step2"],
                 gate=min(c for a in controls.values() for c in a[:2])>=.8,
                 controls=controls,blank=blank)
    outputs["by_concept"]={s:np.mean([data[sp,i] for sp,i in pairs if sp==s],axis=0).tolist() for s in ("dog","cow")}
    accepted=[k for k in pairs if (recog[k][:,:,0]>=.75).all()]
    for scope,subset in (("all",pairs),("recognized",accepted)):
        n=len(subset)
        result=dict(n=n)
        outputs[scope]=result
        if not n:
            continue
        rng=np.random.default_rng(SEED)
        items=sorted(set(i for _,i in subset))
        sumby=np.stack([np.sum([data[sp,i] for sp,j in subset if i==j],axis=0) for i in items])
        nby=np.array([sum(j==i for _,j in subset) for i in items])
        draw=rng.integers(len(items),size=(10000,len(items)))
        boot=sumby[draw].sum(axis=1)/nby[draw].sum(axis=1)[:,None,None]
        result["rate"]=np.mean([data[k] for k in subset],axis=0).tolist()
        result["text_minus_sound_ci"]=np.quantile(boot[:,1]-boot[:,0],[.025,.975],axis=0).tolist()
    outputs["strict"]={}
    for i,j in itertools.combinations(range(3),2):
        subset=[k for k in accepted if (abs(recog[k][i]-recog[k][j])<=np.array([.05,.05,1])).all()]
        outputs["strict"][MODES[i]+"/"+MODES[j]]=dict(n=len(subset),
            rate=np.mean([data[k][[i,j]] for k in subset],axis=0).tolist() if subset else [])
    outputs["relative_blank"]={mode:np.mean([subject(f"{sp}_{i:02}_{mode}",sp,adjusted=True)
                                              for sp,i in pairs],axis=0).tolist() for mode in MODES}
    (HERE/"summary.json").write_text(json.dumps(outputs,indent=2)+"\n")
    print(outputs)
if __name__=="__main__":
    main()
