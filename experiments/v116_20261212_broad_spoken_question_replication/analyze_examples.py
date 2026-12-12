"""Find paired written-versus-spoken answer flips with confident full-vocabulary outputs."""
import json
from collections import Counter,defaultdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
V96=next(HERE.parent.glob("v096_*"))
sys.path.insert(0,str(V96))
from analyze_campaign import load, write


def main():
    _,blocks,rows=load(116)
    targets={b["id"]:b["targets"] for b in blocks}
    recognition={b["id"]:b["recognition"] for b in blocks}
    grouped=defaultdict(dict)
    for r in rows:
        key=tuple(r[k] for k in ("block","t","order","inv","target"))
        grouped[key][r["question_route"]]=r
    counts=Counter()
    cases=[]
    for k,arms in grouped.items():
        a=arms["text"]
        for voice in ("slt","awb"):
            b=arms[voice]
            if not ((a["strict"] and b["wrong"]) or (a["wrong"] and b["strict"])):
                continue
            full_a=a["probs"][a["pred"]]
            full_b=b["probs"][b["pred"]]
            if min(full_a,full_b)<=.5:
                continue
            assert a["labels"]==b["labels"] and a["gold"]==b["gold"]
            direction="loss" if a["strict"] else "gain"
            appeared=recognition[k[0]][k[1]]
            subset="matched" if appeared["matched"] else "recognized" if appeared["recognized"] else "other"
            counts[k[-1],voice,direction,subset]+=1
            target=targets[k[0]][k[1]]
            cases.append(dict(target_id=target["id"],category=target["category"],source=target["source"],
                              target_route=k[-1],voice=voice,direction=direction,recognition=subset,
                              position=a["position"],gold=a["labels"][a["gold"]],
                              strength=min(full_a,full_b),written=a,spoken=b))
    cases.sort(key=lambda x:-x["strength"])
    write(HERE/"strong_flips.json",dict(counts={str(k):v for k,v in counts.items()},cases=cases))
    print(len(cases),"strict flips with both chosen names above 50% of vocabulary mass")

if __name__=="__main__":
    main()
