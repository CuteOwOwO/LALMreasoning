"""Audit presence, token length, and default prediction of the neutral prompts."""
from collections import Counter
import importlib.util
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
TEST = next(ROOT.parent.glob("v249_*"))
spec = importlib.util.spec_from_file_location("neutral_prompt_measure",ROOT/"measure.py")
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)
four = measure.four


def key(row):
    return row["clip"],row["reversed"],row["condition"]


def main():
    out={}
    for model,path in (("omni",four.base.parent.support.MODEL),("omni7b",four.RAW)):
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        normal={}
        for row in map(json.loads,(TEST/model/"rule-first/scores.jsonl").read_text().splitlines()):
            if row["mapping"]=="ABCD":
                normal[key(row)] = len(tokenizer.encode(row["prompt"],add_special_tokens=False))
        for i in range(2):
            data=[r for r in map(json.loads,(ROOT/f"{model}-neutral{i}/scores.jsonl").read_text().splitlines())
                  if key(r) in normal]
            gap=Counter(len(tokenizer.encode(r["prompt"],add_special_tokens=False))-normal[key(r)] for r in data)
            out[f"{model}-neutral{i}"] = dict(length_difference=gap, native_default=sum(r["top"]==r["default"] for r in data), n=len(data))
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
