"""Change answer letters and the final answer instruction's letter order."""
from functools import lru_cache
import importlib.util
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v248_*"))/"measure.py"
sys.path.insert(0,str(source.parent))
from fast_inputs import cache_input

spec = importlib.util.spec_from_file_location("four_way_native",source)
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)
original = four.prompt


def run():
    import argparse
    audit = cache_input(four)
    four.load = lru_cache(maxsize=1)(four.load)
    for labels,reverse in itertools.product(("ABCD","WXYZ"),(False,True)):
        order = labels[::-1] if reverse else labels
        four.LETTERS = labels
        four.DERANGEMENTS = ["".join(p) for p in itertools.permutations(labels)
                            if all(a!=b for a,b in zip(p,labels,strict=True))]
        def prompt(options,heard,mapping,condition,layout,clause_order):
            stem = original(options,heard,mapping,condition,layout,clause_order)
            assert stem.endswith("Answer with A, B, C, or D.\n")
            return stem.replace("Answer with A, B, C, or D.",f"Answer with {', '.join(order[:3])}, or {order[3]}.")
        four.prompt = prompt
        config = argparse.Namespace(model="omni",output=ROOT/f"{labels}-{order}",lo=8,hi=27,batch=10,
            conditions=("audio",),layout="paraphrase",clauses=labels,compact=True,plan=ROOT/"PLAN.md")
        four.run(config)
        (config.output/"launcher.json").write_text(json.dumps(dict(
            code=four.base.p.sha(Path(__file__)),preprocessing=audit),indent=2)+"\n")


if __name__=="__main__":
    run()
