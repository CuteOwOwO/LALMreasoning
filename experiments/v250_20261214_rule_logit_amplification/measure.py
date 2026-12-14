"""Generate matched no-mapping logits for the held-out decoding analysis."""
import argparse
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
source = next(ROOT.parent.glob("v248_*")) / "measure.py"
sys.path.insert(0, str(source.parent))
from fast_inputs import cache_input

spec = importlib.util.spec_from_file_location("four_way_native", source)
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)
make_prompt = four.prompt
NEUTRAL = (
    "A: available answer label. B: available answer label. C: available answer label. D: available answer label.",
    "Listen to the recording. Identify the spoken phrase. The allowed answer labels are A, B, C, and D.",
)


def run(model):
    audit = cache_input(four)
    four.load = lru_cache(maxsize=1)(four.load)
    for index, neutral in enumerate(NEUTRAL):
        def prompt(options, heard, mapping, condition, layout, clause_order):
            constructed = make_prompt(options,heard,four.LETTERS,condition,"m_first",clause_order)
            prefix = f'The recording says "{heard}".\n' if condition=="text" else ""
            _, question_and_suffix = constructed[len(prefix):].split("\n",1)
            return prefix + neutral + "\n" + question_and_suffix
        four.prompt = prompt
        args = argparse.Namespace(model=model,output=ROOT/f"{model}-neutral{index}", lo=0,hi=27,batch=1,
            conditions=("audio","text"), layout="default", clauses=four.LETTERS,compact=True,plan=ROOT/"PLAN.md")
        four.run(args)
        (args.output/"launcher.json").write_text(json.dumps(
            dict(code=four.base.p.sha(Path(__file__)),preprocessing=audit),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",choices=("omni","omni7b"))
    run(parser.parse_args().model)
