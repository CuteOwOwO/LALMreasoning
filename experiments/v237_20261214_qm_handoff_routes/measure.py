"""Identify the text spans supplying the final answer during the handoff."""
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import torch

ROOT=Path(__file__).resolve().parent
path=next(ROOT.parent.glob("v235_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("qm_positions",path)
word=importlib.util.module_from_spec(spec)
spec.loader.exec_module(word)
p=word.p
routes=p.text.routes
support=p.support


class SplitHandoff(p.text.TextHandoff):
    scopes={}

    def attention(self,module,q,k,v,mask,*args,**kwargs):
        layer=self.index.get(module)
        if self.mode=="route" and layer in self.window:
            self.text=self.scopes[layer]
        return super().attention(module,q,k,v,mask,*args,**kwargs)


@torch.inference_mode()
def main(model):
    phase,_=p.phase_one(model)
    selection=p.ROOT/model/"selection.json"
    window=set(json.loads(selection.read_text())["window"])
    gpu,weights,study,net,proc,revision=p.init_model(model)
    route=SplitHandoff(study)
    downstream=range(phase[0],len(route.index))
    routes.MID=set(phase)
    root=ROOT/model
    root.mkdir()
    support.write(root/"runtime.json",dict(model=revision,weights=weights,gpu=gpu,host=platform.node(),
        plan=p.p.sha(ROOT/"PLAN.md"),code=p.p.sha(Path(__file__)),window=sorted(window),phase=phase,
        input=p.p.sha(p.p.MATERIAL/"manifest.json"),selection=p.p.sha(selection)))
    dest=root/"heldout"
    dest.mkdir()
    for i,(batch,meta) in enumerate(p.shared.task_pairs(p.p.MATERIAL,"single")):
        tick=time.monotonic()
        rows,checks=[],[]
        for x,y,sub,_ in p.prepare(model,study,net,proc,batch,meta):
            full=routes.query_indices(x[0]["mask"])["after_audio"]
            spans=word.positions(proc.tokenizer,x[0])
            for item in x[1:]:
                current=word.positions(proc.tokenizer,item)
                assert all(torch.equal(current[k],spans[k]) for k in spans)
            spans["QM"]=torch.cat((spans["Q"],spans["M"])).sort().values
            spans["Other"]=full[~torch.isin(full,spans["QM"])]
            spans["Window"]=full
            with route.installed():
                route.window=()
                route.clean_text={}
                clean=route.run(x,"capture")
                route.text_bank=route.clean_text
                route.clean_text={}
                donor=route.run(y,"capture")
                def record(arm,result):
                    rows.extend(dict(r,arm=arm) for r in p.shared.v226.row_output(result,sub,proc.tokenizer))
                def forward(scopes):
                    route.scopes=scopes
                    route.window=set(scopes)
                    return route.run(x,"route",clean[2],donor[2],"after_audio")
                record("X",clean)
                record("Y",donor)
                record("relay",forward({}))
                closed=forward({j:full for j in downstream})
                record("none",closed)
                checks.append(p.base.compare(clean,closed,0.))
                for label,selection in spans.items():
                    remaining=full[~torch.isin(full,selection)]
                    sc={j:(remaining if j in window else full) for j in downstream}
                    record("restore_"+label,forward(sc))
                    record("remove_"+label,forward({j:selection for j in window}))
        support.write(dest/f"{i:02}.json",dict(rows=rows,checks=checks))
        print(model,i,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
