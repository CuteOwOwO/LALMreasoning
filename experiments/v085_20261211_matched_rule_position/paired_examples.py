"""Descriptive search over all row swaps with fixed name assignment and query."""
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

def main():
    recognition=json.loads((HERE/"input_recognition.json").read_text())["targets"]
    counts=defaultdict(Counter)
    examples=[]
    for path in sorted(HERE.glob("block_*.json")):
        b=json.loads(path.read_text())
        rows=b["results"]
        for t in [0,1]:
            for inv in [0,1]:
                for rules in ("text","sound"):
                    for query in ("text","sound"):
                        pair=[r for r in rows if r["kind"]=="assignment" and
                              (r["t"],r["inv"],r["rules"],r["query"])==(t,inv,rules,query)]
                        first,last=sorted(pair,key=lambda r:r["t"]^r["order"])
                        margins=[r["logits"][r["gold"]]-r["logits"][1-r["gold"]] for r in (first,last)]
                        direction=tuple((v>0)-(v<0) for v in margins)
                        counts[rules+"/"+query][str(direction)]+=1
                        if direction not in ((-1,1),(1,-1)):
                            continue
                        target=b["block"]["targets"][t]
                        examples.append(dict(id=target["id"],category=target["category"],inv=inv,
                            rules=rules,query=query,example_ids=[r["id"] for r in b["block"]["examples"]],
                            first=first,last=last,recognition=recognition[target["id"]],
                            smaller_abs_margin=min(abs(v) for v in margins)))
    assert all(sum(v.values())==2*len(recognition) for v in counts.values())
    examples.sort(key=lambda x:-x["smaller_abs_margin"])
    print(json.dumps(dict(order=["gold_first","gold_last"],sign="1 correct, 0 tie, -1 wrong",
                          counts=counts,strict_reversals=examples),indent=2))
if __name__=="__main__":
    main()
