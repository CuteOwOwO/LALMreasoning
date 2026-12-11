"""Independently check written manifest entries against v081 native recognitions."""
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
V84=next(HERE.parent.glob("v084_*"))
sys.path.insert(0,str(V84))
from recognition_audit import V81, old_signature, match

def main():
    data=json.loads((HERE/"manifest.json").read_text())
    originals={r["id"]:r for r in json.loads((V81/"manifest.json").read_text())}
    evidence={}
    supports={}
    for block in data["blocks"]:
        for row in block["examples"]:
            assert originals[row["id"]]==row
            if row["id"] not in supports:
                s=old_signature(row,"sound")
                assert s["recognized"] and s["free_ok"]
                supports[row["id"]]=float(s["sig"][:,0].min())
        for row in block["targets"]:
            assert originals[row["id"]]==row and row["id"] not in evidence
            s,t=[old_signature(row,m) for m in ("sound","text")]
            assert match(s,t)
            evidence[row["id"]]=dict(min_sound=float(min(s["sig"][:,0])),min_text=float(min(t["sig"][:,0])),
                max_tv=float(np.abs(s["sig"]-t["sig"]).sum(1).max()/2),
                max_full_delta=float(np.abs(s["full"]-t["full"]).max()),
                max_log_odds_delta=float(np.abs(s["odds"]-t["odds"]).max()))
    print(json.dumps(dict(supports=supports,targets=evidence),indent=2))
if __name__=="__main__":
    main()
