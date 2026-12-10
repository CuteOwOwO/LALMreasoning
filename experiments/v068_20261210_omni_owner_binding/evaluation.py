from pathlib import Path
import json
import sys
import importlib.util
import numpy as np
from binding import HERE,V64,ANIMALS,values,gate,FAMILIES
from design import MODES,SEED,write,sha


def evaluator(corrected):
    spec=importlib.util.spec_from_file_location('native_baseline',V64/'analyze.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.FAMILIES=FAMILIES
    module.values=lambda r,a,f,es: values(r,a,f,es,corrected)
    return module


def control_report(corrected):
    return gate(corrected)


def main():
    native=evaluator(False)
    meta,_,rep,_,_=native.load()
    data={}
    for s in range(3):
        d=HERE/f'shard{s}'
        assert all(sha(d/k)==h for k,h in json.loads((d/'complete.json').read_text())['hashes'].items())
    for i,r in enumerate(meta):
        for m in MODES:data[i,m]=json.loads((HERE/f'shard{i%3}'/(r['id']+'_'+m+'.json')).read_text())
    test=[i for i,r in enumerate(meta) if r['fold']>=4]
    out={}
    for proc,corrected in [('native',False),('counterfactual',True)]:
        v=evaluator(corrected);gate,held=control_report(corrected)
        sub=out[proc]=dict(gate=gate,held_named_controls=held)
        sub['selector']={k:v.select(meta,data,rep,ms,gate) for k,ms in [('five',MODES),('natural',MODES[:2])]}
        sub['unfiltered']={m:{f:float(np.mean([v.values(data[i,m],meta[i]['animal'],f,range(4,8)) for i in test])) for f in v.FAMILIES} for m in MODES}
        sub['matched']={}
        for m in MODES[1:]:
            ix=[];strong=[]
            for i in test:
                a=meta[i]['animal']
                p,ok,h,l=v.point(data[i,'sound'],a);q,ok2,h2,l2=v.point(data[i,m],a)
                if ok and ok2:
                    strong.append(i)
                    if np.max(abs(p-q).sum(1)/2)<=.05 and max(abs(h-h2))<=.05 and max(abs(l-l2))<=1:ix.append(i)
            sub['matched'][m]={}
            for tag,rows in [('recognized',strong),('strict',ix)]:
                scores={};sub['matched'][m][tag]=dict(n=len(rows),scores=scores)
                for f in v.FAMILIES:
                    es=[e for e in gate[f] if e>=4]
                    if rows and es:scores[f]=[float(np.mean([v.values(data[i,n],meta[i]['animal'],f,es) for i in rows])) for n in ('sound',m)]
    write(HERE/'summary.json',out)
if __name__=='__main__':main()
