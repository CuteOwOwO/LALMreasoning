"""Retrospective, auditable event-to-typical-source recoding."""
import hashlib,json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
V28=next(HERE.parent.glob("v028_*"))
V26=next(HERE.parent.glob("v026_*"))
FAMILIES={
    "dog":{"dog","dogs","bark","barking","woof","dog bark","barking sound"},
    "human":{"human","humans","person","people","patient","singer","singing","laugh","laughter","laughing","throat clearing","human voice","voice","speech","sneeze","sneezing","cough","coughing"},
    "cat":{"cat","cats","meow","meowing","purr","purring"},
    "bell":{"bell","bell ringing","bell ringing sound"}}
GENERIC={"audio","input","source","unknown","user","object","being","nothing","answer","none","sound","english","you","information","document"}
def label(text):
    s=text.lower().strip().strip(" .!?'\042")
    s=re.sub(r"^(a|the|an) ","",s)
    if "source, as described in the given information, is a dog" in s:return "dog"
    for family,terms in FAMILIES.items():
        if s in terms:return family
    if re.fullmatch("[a-z]+",s) and s not in GENERIC:return s
    return None
def main():
    rows=[]
    controls={}
    for b,p in enumerate([V26]+[V28/f"batch_{i:02d}" for i in range(1,12)]):
        raw=(p/"responses.jsonl").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==json.loads((p/"runtime.json").read_text())["artifact_hashes"]["responses.jsonl"]
        d={(r["arm"],r["index"],r["question"]):r["reply"] for r in map(json.loads,raw.splitlines())}
        def labels(arm,i):return [label(d[arm,i,q]) for q in range(5)]
        controls[str(b)]={arm:labels(arm,0) for arm in ("dog","bell","zero")}
        for i in range(8):
            names=labels("optimized",i)
            fam=names[0] if names[0] and names[0]==names[1] else None
            row=dict(batch=b,index=i,family=fam,replies=[d["optimized",i,q] for q in range(5)],normalized=names,
                     held=names[2:].count(fam) if fam else 0,jitter=labels("jitter",i)[2:].count(fam) if fam else 0,
                     zero=labels("zero",0)[2:].count(fam) if fam else 0)
            row["pass"]=bool(fam and row["held"]>=2 and row["jitter"]>=2 and row["zero"]<2)
            rows.append(row)
    out=dict(candidates=sum(bool(r["family"]) for r in rows),passed=sum(r["pass"] for r in rows),records=rows,controls=controls)
    (HERE/"semantic_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print([(r["batch"],r["index"],r["family"],r["held"],r["jitter"]) for r in rows if r["family"]])
if __name__=="__main__":main()
