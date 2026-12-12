"""Verify whether spoken option errors are case changes or semantic changes."""
from collections import Counter
from analyze_campaign import load, write, ROOT

def main():
    _,_,rows=load(97)
    out={}
    for q in ("text","slt"):
        arm=[r for r in rows if r["question_route"]==q]
        out[q]=dict(n=len(arm),exact_case_correct=sum(r["top"]==r["labels"][r["gold"]] for r in arm),
                    casefold_correct=sum(r["top"].strip().casefold()==r["labels"][r["gold"]].casefold() for r in arm),
                    first_token=Counter(r["top"] for r in arm))
    write(next(ROOT.glob("v097_*"))/"case_audit.json",out)
    print(out)

if __name__=="__main__":
    main()
