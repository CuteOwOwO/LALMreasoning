"""Measure clean and degraded clips with the same native answer scorer."""
import argparse
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v248_*"))/"measure.py"
sys.path.insert(0,str(source.parent))
from fast_inputs import cache_input
from last_logits import install

spec = importlib.util.spec_from_file_location("four_way_native",source)
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)
original = four.prompt


def direct(options,heard,mapping,condition,layout,clause_order):
    lines = "\n".join(f'{label}. "{phrase}"' for label,phrase in zip(four.LETTERS,options,strict=True))
    return "Which phrase is spoken?\n"+lines+"\nAnswer with A, B, C, or D.\n"


def run(model):
    input_check = cache_input(four)
    four.load = lru_cache(maxsize=1)(four.load)
    score_check = install(four)
    destination = ROOT/model
    destination.mkdir()
    for level in ("clean","12","3","-6"):
        four.ROOT = ROOT/f"material-{level}"
        for layout,fn in (("m_first",original),("default",direct)):
            four.prompt = fn
            args = argparse.Namespace(model=model,output=destination/f"{level}-{layout}",
                lo=8,hi=27,batch=10,conditions=("audio",),layout=layout,clauses=four.LETTERS,
                compact=True,plan=ROOT/"PLAN.md")
            four.run(args)
    (destination/"launcher.json").write_text(json.dumps(dict(code=four.base.p.sha(Path(__file__)),
        input_check=input_check, score_check=score_check, score_code=four.base.p.sha(ROOT/"last_logits.py")),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",choices=("omni","omni7b"))
    run(parser.parse_args().model)
