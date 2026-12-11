"""Secondary analysis using pre-existing single-input v081 recognition only."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V81 = next(HERE.parent.glob("v081_*"))
sys.path.insert(0, str(V81))
from analyze import match, recognition


def old_signature(row, mode):
    paths = list(V81.glob(f"shard*/{row['id']}_{mode}.json"))
    assert len(paths) == 1
    return recognition(json.loads(paths[0].read_text()))


def main():
    rows = []
    outcomes = defaultdict(list)
    for path in sorted(HERE.glob("block_*.json")):
        block = json.loads(path.read_text())
        examples = [old_signature(r, "sound") for r in block["examples"]]
        for t, row in enumerate(block["targets"]):
            sound, text = [old_signature(row, m) for m in ("sound", "text")]
            ok = match(sound, text)
            support_ok = all(s["recognized"] and s["free_ok"] for s in examples)
            rows.append(dict(id=row["id"], category=row["category"], target_match=bool(ok),
                             support_sound_named_and_recognized=bool(support_ok)))
            for r in block["results"]:
                if r["kind"] != "assignment" or r["t"] != t or not ok:
                    continue
                a, b = r["logits"]
                acc = .5 if a == b else float(int(b > a) == r["gold"])
                cell = r["rules"] + "/" + r["query"]
                outcomes["matched_target", cell].append(acc)
                if support_ok:
                    outcomes["also_recognized_support", cell].append(acc)
    assert len(rows) == 48
    result = dict(matched=sum(r["target_match"] for r in rows),
                  also_support=sum(r["target_match"] and r["support_sound_named_and_recognized"] for r in rows),
                  rows=rows, cells={str(k): dict(n=len(v), acc=float(np.mean(v))) for k,v in outcomes.items()})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
