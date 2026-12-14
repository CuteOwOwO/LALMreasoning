"""Contrast where the transcript information was placed and in what order."""
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
path=next(ROOT.parent.glob("v235_*"))/"analyze.py"
spec=importlib.util.spec_from_file_location("composition_analysis",path)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

if __name__=="__main__":
    older=next(ROOT.parent.glob("v235_*"))/"voxtral"
    out={"transcripts_in_mapping":p.analyze(older)}
    for order in ("q_first","m_first"):
        folder=ROOT/order/"voxtral"
        out[order]=p.analyze(folder)
        audit=json.loads((folder/"finished.json").read_text())
        assert audit["diagonal"] and max(audit["diagonal"])==0.
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2)
        f.write("\n")
    for k,v in out.items():
        print(k,v.get("native"),v["branch_effect_rms"],v["conflict"])
