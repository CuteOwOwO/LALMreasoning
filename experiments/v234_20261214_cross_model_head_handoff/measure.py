"""Find and validate sparse answer heads for routing lexical audio evidence."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
parent_path=next(ROOT.parent.glob("v233_*"))/"measure.py"
spec=importlib.util.spec_from_file_location("handoff_scanner",parent_path)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
routes=p.text.routes
base,support,shared=p.base,p.support,p.shared


class Heads(p.text.TextHandoff):
    heads={}
    restore=False

    def attention(self,module,q,k,v,mask,*args,**kwargs):
        j=self.index.get(module)
        if self.mode!="route" or j not in self.window:
            return super().attention(module,q,k,v,mask,*args,**kwargs)
        out,extra=routes.Routes.attention(self,module,q,k,v,mask,*args,**kwargs)
        current=[routes.transplant(x,self.audio,y) for x,y in zip((k,v),self.x[j],strict=True)]
        clean=self.text_bank[j]
        replaced=[routes.transplant(x,self.text,y.index_select(2,self.text)) for x,y in zip(current,clean,strict=True)]
        ref,_=self.sdpa(module,q,*replaced,mask,*args,**kwargs)
        ids=self.heads.get(j,())
        if self.restore:
            ref[:,-1,ids,:]=out[:,-1,ids,:]
            out[:,-1]=ref[:,-1]
        else:
            out[:,-1,ids,:]=ref[:,-1,ids,:]
        return out,extra


@torch.inference_mode()
def main(model):
    phase,_=p.phase_one(model)
    window_file=p.ROOT/model/"selection.json"
    window=json.loads(window_file.read_text())["window"]
    gpu,weights,study,net,proc,rev=p.init_model(model)
    route=Heads(study)
    depth=len(route.index)
    nh=(net.config.text_config if model!="omni" else study.reader.config).num_attention_heads
    donor_scope=set(range(phase[0],depth))
    routes.MID=set(phase)
    folder=ROOT/model
    folder.mkdir()
    scores=defaultdict(list)
    dev=next(ROOT.parent.glob("v208_*"))
    support.write(folder/"runtime.json",dict(gpu=gpu,weights=weights,revision=rev,host=platform.node(),seed=2341214,
        code=p.p.sha(Path(__file__)),plan=p.p.sha(ROOT/"PLAN.md"),source_sha=p.p.sha(window_file),stage1=phase,
        window=window,heads=nh,manifest={k:p.p.sha(v/"manifest.json") for k,v in (("dev",dev),("heldout",p.p.MATERIAL))}))
    for split,material in (("dev",dev),("heldout",p.p.MATERIAL)):
        if split=="dev":
            variants={f"{j}-{h}":("remove",{j:[h]}) for j in window for h in range(nh)}
        else:
            rank=sorted((k for k in scores if k!="relay"),key=lambda k:(-np.mean(scores[k]),k))
            chosen=defaultdict(list)
            for k in rank[:4]:
                j,h=map(int,k.split("-"));chosen[j].append(h)
            rng=random.Random(2341214)
            variants={"none":("restore",{}),"window":("restore",{j:list(range(nh)) for j in window}),
                      "top4":("restore",dict(chosen)),"remove_top4":("remove",dict(chosen))}
            if model=="omni":
                pitch_heads={26:[0,5],27:[1,7]}
                variants["pitch_top4"]=("restore",pitch_heads)
                variants["pitch_window"]=("restore",{j:list(range(nh)) for j in (26,27)})
            for i in range(4):
                group={j:rng.sample([h for h in range(nh) if h not in hs],len(hs)) for j,hs in sorted(chosen.items())}
                variants[f"random{i}"]=("restore",group)
            support.write(folder/"selection.json",dict(ranking=rank,dev_scores={k:float(np.mean(v)) for k,v in scores.items()},
                variants=variants,timestamp=time.time()))
        dest=folder/split
        dest.mkdir()
        for n,(batch,meta) in enumerate(shared.task_pairs(material,"single")):
            if split=="dev" and n>=4:
                break
            tick=time.monotonic()
            rows,checks=[],[]
            for x,y,t,_ in p.prepare(model,study,net,proc,batch,meta):
                with route.installed():
                    route.window=()
                    route.clean_text={}
                    X=route.run(x,"capture")
                    route.text_bank=route.clean_text
                    route.clean_text={}
                    Y=route.run(y,"capture")
                    route.text=routes.query_indices(x[0]["mask"])["after_audio"]
                    relay=route.run(x,"route",X[2],Y[2],"after_audio")
                    control=route.run(x,"route",X[2],Y[2],"none")
                    checks.append(base.compare(X,control,0.))
                    for name,result in (("X",X),("Y",Y),("relay",relay)):
                        rows.extend(dict(r,arm=name) for r in shared.v226.row_output(result,t,proc.tokenizer))
                    for name,(mode,heads) in variants.items():
                        route.window=donor_scope if mode=="restore" else set(heads)
                        route.restore=mode=="restore"
                        route.heads=heads
                        result=route.run(x,"route",X[2],Y[2],"after_audio")
                        if name=="none":
                            checks.append(base.compare(X,result,0.))
                        rows.extend(dict(r,arm=name) for r in shared.v226.row_output(result,t,proc.tokenizer))
            if split=="dev":
                baseline=shared.v226.score([r for r in rows if r["arm"]=="relay"])
                for name in variants:
                    scores[name].append(shared.v226.score([r for r in rows if r["arm"]==name])-baseline)
            support.write(dest/f"{n:02}.json",dict(rows=rows,checks=checks))
            print(model,split,n,round(time.monotonic()-tick,2),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
