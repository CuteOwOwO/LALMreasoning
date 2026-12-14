"""Read the same held-out task from native and double-centered residuals."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
fresh=next(ROOT.parent.glob("v256_*"))
rep=next(ROOT.parent.glob("v257_*"))
source=next(ROOT.parent.glob("v254_*"))/"analyze.py"
spec=importlib.util.spec_from_file_location("centering",source)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
torch.set_num_threads(2)


def norms(x,weight,eps):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*weight


def path_for(labels):
    parent=fresh if labels=="ABCD" else rep
    return parent/f"omni-paraphrase-audio-{labels}"/"scores.jsonl"


def ridge(x,y,train_rule):
    x=x[:,:,train_rule].flatten(0,2)
    y=torch.tensor(y[:,train_rule]).repeat(len(x)//(4*sum(train_rule)),1,1).flatten()
    assert len(x)==len(y)
    mean=x.mean(0)
    x=x-mean
    target=torch.nn.functional.one_hot(y,4).float()-.25
    penalty=.1*x.square().sum()/len(x)
    kernel=x@x.T + max(penalty,1e-5)*torch.eye(len(x))
    return mean,x.T@torch.linalg.solve(kernel,target)


def decompose(x, anchor):
    mean=x[:12].mean((0,1),keepdim=True)
    return x-x[:,:,anchor].mean(2,keepdim=True)-(mean-mean[:,:,anchor].mean(2,keepdim=True))


def run():
    weights={}
    for labels in ("ABCD","WXYZ"):
        weights[labels]=torch.load(ROOT/f"{labels}.pt",weights_only=True,mmap=True)
    scores={label:base.read(path_for(label),"audio",label) for label in weights}
    _,rules,_,_,truth=scores["ABCD"]
    anchor,deranged=base.split_rules(rules)
    test=deranged&~anchor
    result={}
    for layer in range(37):
        matrices={}
        for labels,record in weights.items():
            representation=record["states"][:,layer].float().reshape(32,4,24,-1)
            normalized=norms(representation,record["norm"],record["eps"]) if layer<36 else representation
            dc=decompose(representation,anchor)
            normalized_dc=norms(dc,record["norm"],record["eps"]) if layer<36 else dc
            raw=normalized@record["unembedding"].T
            centered=normalized_dc@record["unembedding"].T
            after_norm_centered=decompose(normalized,anchor)@record["unembedding"].T
            data=scores[labels]
            report=dict(raw_lens=base.results(raw[12:].numpy(),truth,test),
                        centered_lens=base.results(centered[12:].numpy(),truth,test),
                        center_after_norm=base.results(after_norm_centered[12:].numpy(),truth,test))
            if layer==36:
                report["native_score_max_abs"]=float(np.abs(raw.numpy()-data[2]).max())
            mat={}
            for name,x in (("raw",representation),("centered",dc)):
                for protocol,mask in (("all_rules",np.ones(len(rules),bool)),("anchors_only",anchor)):
                    mean,w=ridge(x[:12],truth,mask)
                    key=f"{name}_{protocol}"
                    mat[key]=(x,mean,w)
                    report[key]=base.results(((x[12:]-mean)@w).numpy(),truth,test)
            matrices[labels]=(report,mat)
        for lab,other in (("ABCD","WXYZ"),("WXYZ","ABCD")):
            report,probes=matrices[lab]
            for name,(x,_,_) in probes.items():
                _,source_mean,source_w=matrices[other][1][name]
                report["from_other_symbol_"+name]=base.results(((x[12:]-source_mean)@source_w).numpy(),truth,test)
        result[str(layer)]={k:v[0] for k,v in matrices.items()}
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    run()
