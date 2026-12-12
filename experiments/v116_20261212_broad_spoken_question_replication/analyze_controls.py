"""Pair stress-test variants with the matching base context and answer."""
from collections import defaultdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
V96=next(HERE.parent.glob("v096_*"))
sys.path.insert(0,str(V96))
from analyze_campaign import load, cluster, mean, write, METRICS

KEY=("block","t","order","inv","target","question_route")


def estimates(rows):
    effects={}
    for field in METRICS:
        groups=defaultdict(list)
        for test,base in rows:
            groups[test["pair"]].append(test[field]-base[field])
        effects[field]=cluster({p:mean(v) for p,v in groups.items()})
    return effects


def main():
    base={}
    for mode,v in (("text",98),("sound",99),("tts",100)):
        base.update({tuple(r[k] for k in KEY):r for r in load(v)[2]})
    out={}
    for v in (107,108,109,110,111,112,113,114,117):
        cells=defaultdict(list)
        for r in load(v)[2]:
            original=base[tuple(r[k] for k in KEY)]
            if v not in (112,114,117):
                assert r["gold"]==original["gold"] and r["labels"]==original["labels"]
            cell=(r["target"],r["question_route"],r["position"],r["reverse"])
            cells[cell].append((r,original))
        out[str(v)]={"/".join(map(str,k)):dict(n=len(a),condition_minus_base=estimates(a)) for k,a in sorted(cells.items())}
        if v==110:
            checks=defaultdict(list)
            silent_vs_text=defaultdict(list)
            for k,pairs in cells.items():
                for r,a in pairs:
                    text_key=tuple(r[x] if x!="question_route" else "text" for x in KEY)
                    checks[k].append((a,r))
                    silent_vs_text[k].append((r,base[text_key]))
            out["110_voice_minus_silence"]={"/".join(map(str,k)):dict(n=len(a),effect=estimates(a)) for k,a in sorted(checks.items())}
            out["110_silence_minus_text"]={"/".join(map(str,k)):dict(n=len(a),effect=estimates(a)) for k,a in sorted(silent_vs_text.items())}
    write(V96/"control_contrasts.json",out)

if __name__=="__main__":
    main()
