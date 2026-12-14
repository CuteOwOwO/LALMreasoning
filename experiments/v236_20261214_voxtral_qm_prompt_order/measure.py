"""Reorder the same semantically loaded question and option spans."""
import importlib.util
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parent
f=next(ROOT.parent.glob("v235_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("lexical_combo",f)
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


def task_input(proc,model,task,batch):
    assert model=="voxtral" and task=="single"
    conv=[]
    for meta,files in batch:
        x,y=meta["options"]
        first,second=("second","first") if meta["mapping"] else ("first","second")
        q=f'Which phrase is spoken: "{x}" or "{y}"?\n'
        m=f"A: {first} listed phrase. B: {second} listed phrase.\n"
        prompt=q+m if ORDER=="q_first" else m+q
        conv.append([dict(role="user",content=[dict(type="audio",path=str(files[0])),
                                             dict(type="text",text=prompt+"Answer with A or B.\n")])])
    return proc.apply_chat_template(conv,tokenize=True,return_dict=True,return_tensors="pt",padding=True)


def positions(tok,item):
    last=int(item["mask"].nonzero()[-1,0])
    ids=item["ids"][last+1:].tolist()
    def decode(x):
        return tok.decode(x,skip_special_tokens=False)
    content=decode(ids)
    q=content.index("Which phrase is spoken:")
    m=content.index("A: ")
    end=content.index("Answer with",max(q,m))
    bounds={"Q":(q,m if q<m else end),"M":(m,q if m<q else end)}
    offsets=[len(decode(ids[:i])) for i in range(len(ids)+1)]
    regions={}
    for label,(start,stop) in bounds.items():
        regions[label]=[last+1+i for i,(a,b) in enumerate(zip(offsets,offsets[1:]))
                        if max(0,min(stop,b)-max(start,a)) and 2*(min(stop,b)-max(start,a))>=b-a]
        assert regions[label]
    return {k:torch.tensor(v,dtype=torch.long,device="cuda") for k,v in regions.items()}


if __name__=="__main__":
    modes=("q_first","m_first") if sys.argv[1]=="both" else (sys.argv[1],)
    proxy=parent.p.init_model
    cache={}
    def same_model(model):
        if model not in cache:
            cache[model]=proxy(model)
        return cache[model]
    parent.p.init_model=same_model
    for ORDER in modes:
        assert ORDER in ("q_first","m_first")
        destination=ROOT/ORDER
        destination.mkdir()
        (destination/"PLAN.md").write_bytes((ROOT/"PLAN.md").read_bytes())
        parent.ROOT=destination
        parent.shared.task_input=task_input
        parent.positions=positions
        parent.main("voxtral")
