"""Paired cluster bootstrap for the independent-probe accuracy increment."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = next(HERE.parent.glob("v140_*/results.json"))
SEED = 1431212


def main():
    result = json.loads(INPUT.read_bytes())["predictions"]
    probe = np.asarray(result["also_probe"]["per_event_pair"])
    rng = np.random.default_rng(SEED)
    bootstrap = rng.integers(len(probe),size=(10000,len(probe)))
    report = {}
    for baseline in ("recognition","recognition_and_acoustics"):
        delta = probe - np.asarray(result[baseline]["per_event_pair"])
        report[baseline] = dict(mean=float(delta.mean()),
                               interval=np.quantile(delta[bootstrap].mean(axis=1), [.025,.975]).tolist(),
                               wins=int((delta>0).sum()), ties=int((delta==0).sum()),
                               n=len(delta))
    (HERE/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
