"""Exact optimal success under a coordinate-read budget for two pitch encodings."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import platform

HERE = Path(__file__).resolve().parent


def run():
    path = HERE / "results.json"
    assert not path.exists()
    worlds = list(product(range(12), repeat=2))
    shifts = list(range(1, 12))
    data = []
    for a, b in worlds:
        distance = (b-a) % 12
        assert (a+distance) % 12 == b
        data.append(((a, b), (a, distance)))
    assert len({rel for _, rel in data}) == len(worlds) == 144
    result = []
    for k, question, encoding, budget in product(shifts, ("pitch", "interval"), (0, 1), (0, 1, 2)):
        options = []
        for indices in combinations(range(2), budget):
            observed = defaultdict(Counter)
            for absolute, relative in data:
                a, b = absolute
                fields = (absolute, relative)[encoding]
                obs = tuple(fields[i] for i in indices)
                updated_b = (b+k) % 12
                answer = updated_b if question == "pitch" else (updated_b-a) % 12
                observed[obs][answer] += 1
            options.append((sum(max(counts.values()) for counts in observed.values()), indices))
        best = max(n for n, _ in options)
        result.append(dict(shift=k, question=question, encoding=("absolute", "relative")[encoding],
                           budget=budget, best_correct=best, n=len(worlds),
                           optimal_columns=[ix for n, ix in options if n==best]))
    payload = dict(python=platform.python_version(), script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   design_sha256=sha256(json.dumps([data, shifts]).encode()).hexdigest(), cells=result)
    path.write_text(json.dumps(payload, indent=2)+"\n")
    for question, enc, budget in product(("pitch","interval"), ("absolute","relative"), (0,1,2)):
        cells = [r for r in result if (r["question"],r["encoding"],r["budget"])==(question,enc,budget)]
        assert len(cells)==11
        print(question, enc, budget, sum(r["best_correct"] for r in cells), "/", sum(r["n"] for r in cells))


if __name__ == "__main__":
    run()
