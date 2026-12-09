"""Pair every optimized point's two raw search replies for a wording audit."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PARENT=next(HERE.parent.glob("v026_*"))

def main():
    batches=[PARENT]+[HERE/f"batch_{i:02d}" for i in range(1,12)]
    with (HERE/"naming_audit.tsv").open("w") as f:
        w=csv.writer(f,delimiter="\t")
        w.writerow(["batch","point","search_1","search_2","heldout_1","heldout_2","heldout_3"])
        for n,b in enumerate(batches):
            rows=[json.loads(s) for s in (b/"responses.jsonl").read_text().splitlines()]
            selected={(r["index"],r["question"]):r["reply"] for r in rows if r["arm"]=="optimized"}
            assert len(selected)==48
            for i in range(8):
                w.writerow([n,i]+[selected[i,q] for q in range(5)])
if __name__=="__main__":main()
