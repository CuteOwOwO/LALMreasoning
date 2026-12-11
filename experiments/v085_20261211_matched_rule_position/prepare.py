"""Freeze recognition-only cohort and document its coverage."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V84 = next(HERE.parent.glob("v084_*"))
sys.path.insert(0, str(V84))
from recognition_audit import V81, match, old_signature

SEED = 851211
def rank(row):
    return hashlib.sha256(f"{SEED}/{row['id']}".encode()).digest()

def main():
    rows = json.loads((V81 / "manifest.json").read_text())
    excluded, old_pairs = set(), set()
    for path in V84.glob("block_*.json"):
        b = json.loads(path.read_text())
        excluded.update(r["source"] for r in b["targets"] + b["examples"])
        old_pairs.add(frozenset(r["category"] for r in b["examples"]))
    assert len(excluded) == 96
    examples, queries = {}, defaultdict(list)
    used = excluded.copy()
    stages = Counter()
    for r in sorted(rows, key=rank):
        if r["source"] in excluded:
            continue
        k = r["category"]
        sig = old_signature(r, "sound")
        if r["fold"] == 1:
            if sig["recognized"] and sig["free_ok"] and k not in examples and r["source"] not in used:
                examples[k] = r
                used.add(r["source"])
        else:
            stages["target_pool_clips"] += 1
            if match(sig, old_signature(r, "text")):
                stages["matched_clips"] += 1
                if r["source"] not in used:
                    queries[k].append(r)
                    used.add(r["source"])
    eligible = sorted((k for k in examples if queries[k]), key=lambda k: (-len(queries[k]),k))
    blocks = []
    while len(eligible) >= 2:
        a = eligible.pop(0)
        b = next((k for k in eligible if frozenset((a,k)) not in old_pairs), None)
        if b is None:
            continue
        eligible.remove(b)
        n = min(6, len(queries[a]),len(queries[b]))
        for rep in range(n):
            blocks.append(dict(pair=len(set(x["pair"] for x in blocks)) if rep==0 else blocks[-1]["pair"],
                               rep=rep,examples=[examples[a],examples[b]],targets=[queries[a][rep],queries[b][rep]]))
    out = dict(seed=SEED,counts=stages, eligible_sources={k:len(v) for k,v in queries.items()},
               support_available=sorted(examples),blocks=blocks)
    with (HERE/"manifest.json").open("x") as f:
        json.dump(out,f,ensure_ascii=False,indent=2)
    print(stages, "blocks",len(blocks),"pairs",len(set(b["pair"] for b in blocks)))

if __name__ == "__main__":
    main()
