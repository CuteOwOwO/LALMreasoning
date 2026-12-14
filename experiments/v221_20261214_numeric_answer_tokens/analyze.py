"""Use the same head contrasts and check native numeric-choice direction."""
import importlib.util
import json
from pathlib import Path
from collections import defaultdict
import statistics

ROOT=Path(__file__).resolve().parent
script=next(ROOT.parent.glob("v216_*"))/"analyze.py"
spec=importlib.util.spec_from_file_location("numeric_head_analysis",script)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

if __name__=="__main__":
    target=ROOT/"sentence"
    p.main(target,"heldout")
    scores=defaultdict(list)
    for file in sorted((target/"results").glob("*.json")):
        for r in json.loads(file.read_text())["rows"]:
            k=r["source"],r["donor"]
            if r["donor"] in ("X","Y"):
                scores[k].append((r["logits"][0]-r["logits"][1])*(-1)**(r["order"]+r["mapping"]))
    assert len(scores)==64 and all(len(v)==4 for v in scores.values())
    gate={k:sum(statistics.mean(v)*direction>0 for (_,world),v in scores.items() if k==world)
          for k,direction in (("X",1),("Y",-1))}
    with (target/"gate.json").open("x") as f:
        json.dump(gate,f)
        f.write("\n")
    print(gate)
