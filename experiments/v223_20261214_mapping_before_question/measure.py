"""Use the opposite order of prompt spans with the v219 frozen design."""
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parent
p219=next(ROOT.parent.glob("v219_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("ordered_features_parent",p219)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
original=p.support.prompt


def reordered_prompt(question,mapping):
    text=original(question,mapping)
    labels=text.index("A: ",text.index(question))
    instruction=text.index("Answer with",labels)
    return text[:text.index(question)]+text[labels:instruction].strip()+"\n"+question+"\n"+text[instruction:]


def spans(study,case,task,mapping):
    tokenizer=study.runner.proc.tokenizer
    question=p.support.TEST[task]
    text=reordered_prompt(question,mapping)
    enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    q=text.index(question)
    a=text.index("A: ")
    end=text.index("Answer with",q)
    spans={"question":[],"mapping":[]}
    cursor=0
    for i,(token,flag) in enumerate(zip(case["ids"].tolist(),case["mask"].tolist())):
        if i and flag and bool(case["mask"][i-1]):
            continue
        assert enc.input_ids[cursor]==token
        first,last=enc.offset_mapping[cursor]
        cursor+=1
        for label,lo,hi in (("mapping",a,q),("question",q,end)):
            overlap=max(0,min(hi,last)-max(lo,first))
            if overlap and 2*overlap>=last-first:
                spans[label].append(i)
                break
    assert cursor==len(enc.input_ids) and all(spans.values())
    return spans


if __name__=="__main__":
    p.ROOT=ROOT
    p.support.prompt=reordered_prompt
    p.span_positions=spans
    p.main()
