"""Recompute the equal-logit projection from the actual decoder state."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
def parent(version):
    return next(HERE.parent.glob(version+"_*"))
V38,V46,V54=map(parent,("v038","v046","v054"))
sys.path[:0]=[str(V54),str(V46),str(V38)]
from engine import Runner,V6,save,sha
from geometry import load_layer,width
from tasks import PAIRS


def parameters(layer):
    x,classes,model=load_layer(layer)
    txt=x[1,:,:18]
    center=txt.mean(axis=1)
    scale=width(txt-center[:,None])
    distance=np.stack([np.linalg.norm((x[1,:,18:30]-c)/scale,axis=-1) for c in center]).min(0)
    r=float(distance.max())
    params={}
    for pair in PAIRS[:2]:
        idx=[classes.index(a) for a in pair]
        coefs=[]
        for i in range(3):
            train=x[i,idx,:18].reshape(36,-1)
            model=LogisticRegression(C=1,solver="liblinear",random_state=20261210)
            model.fit((train-train.mean(axis=0))/5,np.repeat([0,1],18))
            coefs.append(model.coef_[0]/5)
        w=np.stack(coefs,axis=1)
        u,s,_=np.linalg.svd(w*scale[:,None],full_matrices=False)
        transform=u[:,s>s[0]*1e-10]
        for a,j in zip(pair,idx):
            params[a]=(center[j],transform,w)
    return center,scale,r,params


class LiveIntervention(Runner):
    @torch.inference_mode()
    def evaluate(self,row,qs,layers,all_centers,scale,r,pivot,basis,weights,random):
        prefix,emb,digest=self.prefix(row)
        anchor=len(emb)-1
        before=self.prefix
        self.prefix=lambda _: (prefix,emb,digest)
        positions=[]
        results={}
        v=random-basis@(basis.T@random)
        v=v/v.norm()
        try:
            for arm in ("baseline","toward","random"):
                def hook(_, args, out):
                    h=out[0] if isinstance(out,tuple) else out
                    z=h[:,anchor].float()
                    y=(z-pivot)/scale
                    fixed=(y@basis)@basis.T
                    free=y-fixed
                    allowed=(.98*r)**2-(fixed**2).sum(-1,keepdim=True)
                    limit=allowed.clamp_min(0).sqrt()
                    shrink=(limit/free.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1)
                    delta=(shrink-1)*free
                    delta=torch.where(allowed>=0,delta,0.)
                    update=z
                    if arm=="toward":
                        update=z+scale*delta
                    elif arm=="random":
                        update=z+scale*v*delta.norm(dim=-1,keepdim=True)
                    edited=h.clone()
                    edited[:,anchor]=update.to(h.dtype)
                    actual=edited[:,anchor].float()
                    dist=((actual[:,None]-all_centers[None])/scale).norm(dim=-1).min(dim=-1).values
                    positions.append(dict(arm=arm,distances=dist.tolist(),inside=(dist<=r).tolist(),
                                          feasible=(allowed[:,0]>=0).tolist(),
                                          margin_error=((actual-z)@weights).abs().amax(dim=-1).tolist()))
                    return (edited,*out[1:]) if isinstance(out,tuple) else edited
                handle=self.lm.model.layers[layers-1].register_forward_hook(hook)
                try:
                    results[arm]=self.score(row,qs,batch=8)["answers"]
                finally:
                    handle.remove()
        finally:
            self.prefix=before
        return dict(id=row["sample_id"],concept=row["concept"],source=row["modality"],answers=results,
                    waveform_sha=digest,positions=positions)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer",required=True,type=int,choices=[12,24])
    args=parser.parse_args()
    folder=HERE/f"block_{args.layer}"
    folder.mkdir(exist_ok=True)
    expected={"cat","sheep","dog","cow"}
    rows=[r for r in map(json.loads,(V6/"manifest.jsonl").read_text().splitlines())
          if r["concept"] in expected and r["item"]>=33 and r["modality"]!="text"]
    assert len(rows)==24
    center,scale,r,params=parameters(args.layer)
    checkpoints=LiveIntervention([Path(__file__),HERE/"protocol.md",V46/"queries.json",
                                  V6/"features_index.jsonl",V54/"geometry.py"])
    raw=json.loads((V46/"queries.json").read_text())
    queries={a:checkpoints.prepare([q for q in raw[str(i)] if q.get("depth",-1)<2])
             for i,pair in enumerate(PAIRS[:2]) for a in pair}
    dest=folder/"records"
    dest.mkdir(exist_ok=True)
    save(folder/"runtime.json",checkpoints.meta)
    def g(a):
        return torch.as_tensor(a,dtype=torch.float32,device="cuda")
    rng=np.random.default_rng(20261210)
    for i,row in enumerate(rows):
        path=dest/(row["sample_id"]+".json")
        rand=g(rng.normal(size=len(scale)))
        a=row["concept"]
        if not path.exists():
            save(path,checkpoints.evaluate(row,queries[a],args.layer,g(center),g(scale),r,*map(g,params[a]),rand))
        if i%6==0:
            print(i+1,len(rows),row["sample_id"],flush=True)
    save(folder/"complete.json",dict(records={p.name:sha(p) for p in sorted(dest.glob("*.json"))},n=len(rows),radius=r))
if __name__=="__main__":
    main()
