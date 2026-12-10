"""Estimate selection by a fixed source per recognized animal, without using test labels."""
import json
import sys
from pathlib import Path
import numpy as np
from evaluation import HERE,V64,evaluator,control_report
from design import ANIMALS,MODES,write


def main():
    meta=json.loads((V64/'manifest.json').read_text());original=json.loads((HERE/'summary.json').read_text())
    rows={}
    for i,r in enumerate(meta):
        for m in MODES:
            rows[i,m]=json.loads((HERE/f'shard{i%3}'/(r['id']+'_'+m+'.json')).read_text())
    out={}
    for proc,corrected in [('native',False),('counterfactual',True)]:
        v=evaluator(corrected);gate,_=control_report(corrected)
        for tag,ms in [('five',MODES),('natural',MODES[:2])]:
            # No gold used to assign a test group. All arms share this one predicted label.
            group=[np.mean([v.rec(rows[i,m])[1].mean(0) for m in ms],axis=0).argmax() for i in range(len(meta))]
            for family in v.FAMILIES:
                dev=[e for e in gate[family] if e<4];hold=[e for e in gate[family] if e>=4]
                if not dev or not hold:continue
                main=original[proc]['selector'][tag][family]
                selected=[]
                for g in range(4):
                    ix=[i for i,r in enumerate(meta) if r['fold']<=2 and group[i]==g]
                    if ix:
                        scores=[np.mean([v.values(rows[i,m],meta[i]['animal'],family,dev) for i in ix]) for m in ms]
                        selected.append(ms[np.argmax(scores)])
                    else:selected.append(main['fixed'])
                it=[i for i,r in enumerate(meta) if r['fold']>=4]
                scores=np.stack([v.values(rows[i,selected[group[i]]],meta[i]['animal'],family,hold) for i in it])
                pred=np.stack([v.values(rows[i,m],meta[i]['animal'],family,hold) for i,m in zip(it,main['picks']['ridge_entry'])])
                out['/'.join((proc,tag,family))]=dict(choice=selected,accuracy=float(scores.mean()),
                        ridge_minus_class=float((pred-scores).mean()),ci=v.paired_ci(pred-scores,[meta[i] for i in it]))
    write(HERE/'class_baseline.json',out)
if __name__=='__main__':main()
