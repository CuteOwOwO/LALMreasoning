"""Check the scored factorial design directly against the immutable row records."""
import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("text", "sound")
NAMES = ("David", "Ben")
manifest = json.loads(next(HERE.parent.glob("v081_*/manifest.json")).read_text())
source_rows = {r["id"]: r for r in manifest}
runtime = json.loads((HERE / "runtime.json").read_text())
for name in ("run.py", "README.md"):
    archive = HERE / ("DESIGN.md" if name == "README.md" else name)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == runtime["hashes"][str(HERE/name)]
total = 0
used = set()
for p, rep in itertools.product(range(12), range(2)):
    b = json.loads((HERE/f"block_{p:02d}_{rep}.json").read_text())
    assert (b["pair"], b["rep"]) == (p, rep)
    for j, role in enumerate(("examples", "targets")):
        for t, row in enumerate(b[role]):
            assert source_rows[row["id"]] == row
            assert row["fold"] == (1, 5)[j] and row["concept_index"] == p + 12*t
            assert row["source"] not in used
            used.add(row["source"])
    seen = set()
    for row in b["results"]:
        t, order, inv = row["t"], row["order"], row["inv"]
        rules, query, kind = row["rules"], row["query"], row["kind"]
        assert row["audio_segments"] == 2*(rules=="sound") + (query=="sound")
        key = (t, order, inv, rules, query, kind, row["option_order"])
        assert key not in seen
        seen.add(key)
        if kind == "assignment":
            assert row["labels"][row["gold"]] == NAMES[t ^ inv]
        else:
            assert rules == query == "sound" and inv == 0
            idx = (1 if kind.startswith("Example 2") else 0) ^ order
            if kind.endswith("reviewer"):
                assert row["labels"][row["gold"]] == NAMES[idx]
            else:
                assert row["gold"] == ((t if kind == "Target" else idx) ^ row["option_order"])
        assert 0 < sum(row["probs"]) <= 1.00001
    assert len(seen) == 64
    total += len(seen)
assert (len(used), total) == (96, 1536)
print("24 blocks, 96 distinct sources, 1536 distinct within-block cells; hashes, folds, labels, audio counts verified.")
