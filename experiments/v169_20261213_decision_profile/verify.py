"""Independent scalar verification of uncalibrated held-out decisions and controls."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("text", "tts", "sound", "silence")


def verify():
    report = json.loads((HERE / "results.json").read_text())
    provenance = json.loads((HERE / "provenance.json").read_text())
    for v, fmt in (("v121", "block_{:03}.json"), ("v126", "omni_block_{:03}.json")):
        folder = next(HERE.parent.glob(v + "_*"))
        signature = provenance["sources"][v]["files"]["manifest"]
        raw_manifest = (folder / "manifest.json").read_bytes()
        assert hashlib.sha256(raw_manifest).hexdigest() == signature
        counters = {}
        for b in json.loads(raw_manifest)["blocks"]:
            partition = int(b["pair"] in report["test"])
            f = folder / fmt.format(b["id"])
            raw = f.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == provenance["sources"][v]["files"]["outputs"][f.name]
            decoded = json.loads(raw)
            for j, r in zip(b["jobs"], decoded["rows"], strict=True):
                if j["task"] != "shift":
                    continue
                shift = j["shift"]
                events = [0, 1] if j["mode"] == "silence" else [j["event"]]
                z = [math.exp(x-max(r["logits"])) for x in r["logits"]]
                for e in events:
                    key = partition, j["mode"]
                    totals = counters.setdefault(key, [0, 0., 0.])
                    totals[0] += 1
                    totals[1] += sum(z[2*e:2*e+2])/sum(z)
                    totals[2] += sum(z[shift::2])/sum(z)
        rows = {p:[] for p in (0,1)}
        for p in rows:
            for frac in range(11):
                w = frac/10
                row = []
                for m in MODES:
                    n, ed, sd = counters[p,m]
                    assert n == (800 if not p else 960)
                    row.append((w*ed+(1-w)*sd)/n)
                rows[p].append(row)
        arm = report["models"][v]["identity"]
        for i, expected in enumerate(rows[1]):
            assert max(abs(x-y) for x,y in zip(arm["held_by_weight"][i],expected)) < 1e-12
        choice = [max(range(3), key=lambda m: round(s[m],12)) for s in rows[0]]
        fixed = max(range(3),key=lambda m:round(sum(s[m] for s in rows[0])/11,12))
        expected_gain = sum(s[i]-s[fixed] for s,i in zip(rows[1],choice))/11
        assert abs(expected_gain-arm["gain"]) < 1e-12
        assert [MODES[i] for i in choice] == arm["selected"]
        assert abs(report["models"][v]["blind"]["gain"] - expected_gain) < 1e-12
        assert report["models"][v]["shift_known"]["gain"] == 0
        print(v, "verified both held partitions, all costs, and provenance")


if __name__ == "__main__":
    verify()
