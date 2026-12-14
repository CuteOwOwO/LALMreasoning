"""Test whether the selected heads depend on the A/B readout vocabulary."""
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parent
parent_path=next(ROOT.parent.glob("v220_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("head_transfer_runner",parent_path)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
support=p.support
original=support.prompt


def numeric_prompt(question,mapping):
    return original(question,mapping).replace("A: ", "1: ").replace("B: ", "2: ").replace(
        "Answer with A or B.","Answer with 1 or 2.")


class NumericStudy(support.Study):
    def labels(self):
        tokenizer=self.runner.proc.tokenizer
        prefix=tokenizer.encode(support.SUFFIX,add_special_tokens=False)
        labels=[]
        for word in ("1","2"):
            combined=tokenizer.encode(support.SUFFIX+word,add_special_tokens=False)
            assert combined[:-1]==prefix and tokenizer.decode(combined[-1:])==word
            labels.append(combined[-1])
        return labels


if __name__=="__main__":
    p.ROOT=ROOT
    support.prompt=numeric_prompt
    support.Study=NumericStudy
    p.main("sentence")
