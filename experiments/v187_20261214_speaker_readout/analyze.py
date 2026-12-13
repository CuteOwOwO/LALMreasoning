"""Check the matched cross-sentence results and compare same vs other embeddings."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v186_*"))
LABELS = ("yes", "no")
ORDERS = ("bf16", "fp32")


def main():
    path = PARENT/"manifest.json"
    mhash = hashlib.sha256(path.read_bytes()).hexdigest()
    runtime = json.loads((HERE/"runtime.json").read_text())
    assert runtime["manifest"] == mhash
    assert runtime["sha"] == hashlib.sha256((HERE/"measure.py").read_bytes()).hexdigest()
    cases = []
    vectors = []
    for b in json.loads(path.read_text())["blocks"]:
        raw = json.loads((HERE/"results"/f"{b['id']:03}.json").read_text())
        assert raw["manifest"] == mhash
        jobs = [j for j in b["jobs"] if j["condition"] == "cross_sentence"]
        for j, row in zip(jobs, raw["rows"], strict=True):
            assert (row["speaker"], row["order"], row["different"], row["polarity"], row["gold"]) == (
                j["speaker"], j["order"], j["different"], j["mapping"], j["different"] ^ j["mapping"])
            assert ("same voice?" in row["prompt"]) != bool(row["polarity"])
            cases.append((b["id"], row))
        assert [v["voice"] for v in raw["cosine"]] == b["voices"]
        vectors.extend(raw["cosine"])
    assert len(cases) == 192 and len(vectors) == 24
    summary = {"vectors": dict(nearer=sum(v["same"] > v["other"] for v in vectors), total=len(vectors),
                               mean_same=sum(v["same"] for v in vectors)/len(vectors),
                               mean_other=sum(v["other"] for v in vectors)/len(vectors))}
    for row_index, precision in enumerate(ORDERS):
        summary[precision] = {}
        for polarity in ("both", 0, 1):
            pairs = defaultdict(dict)
            totals = Counter()
            states = defaultdict(list)
            for block, row in cases:
                if polarity != "both" and row["polarity"] != polarity:
                    continue
                top = row["top"][row_index].strip().casefold()
                correct = top == LABELS[row["gold"]]
                different = row["different"]
                states[different].append(correct)
                key = (block, row["speaker"], row["order"], row["polarity"])
                pairs[key][different] = correct
                totals[top] += 1
            assert all(len(v) == 2 for v in pairs.values())
            summary[precision][str(polarity)] = dict(
                same=[sum(states[0]), len(states[0])],
                different=[sum(states[1]), len(states[1])],
                paired=[sum(all(v.values()) for v in pairs.values()), len(pairs)],
                top=dict(totals))
    with (HERE/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
