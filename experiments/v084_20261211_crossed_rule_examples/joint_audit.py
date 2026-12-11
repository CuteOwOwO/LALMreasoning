"""Secondary diagnostic: within-context position reports and new-label use."""
from pathlib import Path
from collections import Counter
import json

HERE = Path(__file__).resolve().parent
rows = []
for path in sorted(HERE.glob("block_*.json")):
    block = json.loads(path.read_text())
    data = block["results"]
    for target in range(2):
        for order in range(2):
            selected = [r for r in data if r["order"] == order and r["t"] == target
                        and r["rules"] == r["query"] == "sound"]
            checks = [r for r in selected if r["kind"] != "assignment"]
            assignment = [r for r in selected if r["kind"] == "assignment"]
            assert len(checks) == 8 and len(assignment) == 2

            def hit(r):
                return r["logits"][r["gold"]] > r["logits"][1-r["gold"]]

            rows.append(dict(pair=block["pair"], rep=block["rep"], target=target, order=order,
                             all_checks_pass=all(hit(r) for r in checks),
                             inverse_scores={str(r["inv"]):hit(r) for r in assignment}))
assert len(rows)==96
passed = [r for r in rows if r["all_checks_pass"]]
scores = Counter(sum(r["inverse_scores"].values()) for r in passed)
print(json.dumps(dict(n=len(rows), passed=len(passed), among_passed_inverse_correct=scores,
                      among_passed_original_correct=sum(r["inverse_scores"]["0"] for r in passed),
                      rows=rows), indent=2))
