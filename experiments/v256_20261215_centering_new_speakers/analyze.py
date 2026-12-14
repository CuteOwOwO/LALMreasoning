"""Summarize new speaker and template transfer conditions."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
src=next(ROOT.parent.glob("v255_*"))/"analyze.py"
spec=importlib.util.spec_from_file_location("controls",src)
control=importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)
base=control.base


def diagnose(path, source=None):
    fields=path.parent.name.split("-")
    modality,labels=fields[-2:]
    data=base.read(path,modality,labels)
    assert len(data[0])==16
    result=control.experiment(data,shuffle_count=0)
    if source is not None:
        sdata=base.read(source,source.parent.name.split("-")[-2],labels)
        assert data[0:2]==sdata[0:2]
        _,rules,z,_,truth=data
        anchor,der=base.split_rules(rules)
        rr=sdata[2][:12].mean(axis=(0,1),keepdims=True)
        target=z[12:]
        out=target-target[:,:,anchor].mean(axis=2,keepdims=True)-(rr-rr[:,:,anchor].mean(axis=2,keepdims=True))
        result["rule_offset_from_other_condition"]=base.results(out,truth,der&~anchor)
    return result


if __name__=="__main__":
    dirs=sorted(ROOT.glob("omni*"))
    results={}
    for folder in dirs:
        path=folder/"scores.jsonl"
        source=None
        if "-alternate-" in folder.name:
            src_name=folder.name.replace("-alternate-","-m_first-" if folder.name.startswith("omni7b") else "-paraphrase-")
            source=ROOT/src_name/"scores.jsonl"
        results[folder.name]=diagnose(path,source)
    print(json.dumps(results,indent=2))
