import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
parent=lambda version: next(HERE.parent.glob(version+"_*"))
V38,V46=map(parent,("v038","v046"))
sys.path[:0]=[str(V46),str(V38)]
from engine import Runner,V6,save,sha
from tasks import PAIRS


class Intervention(Runner):
    @torch.inference_mode()
    def evaluate(self, row, prepared, changes, centers, scale, threshold, layer):
        prefix, emb, digest=self.prefix(row)
        anchor=len(emb)-1
        block=self.lm.model.layers[layer-1]
        outcomes={}
        loc=[]
        prepared_prefix=self.prefix
        self.prefix=lambda _: (prefix,emb,digest)
        try:
            for name,delta in zip(("baseline","toward","random"),(None,changes[0],changes[1])):
                def hook(_, args, out):
                    values=out[0] if isinstance(out,tuple) else out
                    edited=values if delta is None else values.clone()
                    if delta is not None:
                        edited[:,anchor]=(values[:,anchor].float()+delta).to(values.dtype)
                    pos=edited[:,anchor].float()
                    dist=torch.linalg.vector_norm((pos[:,None]-centers[None])/scale,dim=-1).min(dim=-1).values
                    loc.append(dict(arm=name,distances=dist.tolist(),inside=(dist<=threshold).tolist()))
                    return (edited,*out[1:]) if isinstance(out,tuple) else edited
                h=block.register_forward_hook(hook)
                try:
                    outcomes[name]=self.score(row,prepared,batch=8)["answers"]
                finally:
                    h.remove()
        finally:
            self.prefix=prepared_prefix
        return dict(id=row["sample_id"],concept=row["concept"],source=row["modality"],answers=outcomes,
                    waveform_sha=digest,positions=loc)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts-root",type=Path)
    parser.add_argument("--layer",type=int,choices=(12,24),required=True)
    args=parser.parse_args()
    folder=HERE/f"block_{args.layer}"
    geo=json.loads((folder/"geometry.json").read_text())
    selected={r["id"] for r in geo["points"] if r.get("cross")}
    qbank=json.loads((V46/"queries.json").read_text())
    tasks={str(i):[q for q in qbank[str(i)] if q.get("depth",-1)<2] for i in range(4)}
    rset={r["sample_id"]:r for r in map(json.loads,(V6/"manifest.jsonl").read_text().splitlines())
          if r["sample_id"] in selected}
    bank=np.load(folder/"deltas.npz")
    runner=Intervention([Path(__file__),HERE/"protocol.md",folder/"geometry.json",folder/"deltas.npz",V46/"queries.json"])
    prep={pair:runner.prepare(tasks[str(i)]) for i,pair in enumerate(PAIRS)}
    span={a:p for p in PAIRS for a in p}
    save(folder/"runtime.json",runner.meta)
    dest=folder/"records"
    dest.mkdir(exist_ok=True)
    def g(x):
        return torch.as_tensor(x,device="cuda",dtype=torch.float32)
    center,scale=g(bank["centers"]),g(bank["scale"])
    for i,key in enumerate(sorted(selected)):
        r=rset[key]
        if r["modality"]=="tts" and args.tts_root is not None:
            r["waveform_path"]=str(args.tts_root/Path(r["waveform_path"]).name)
        p=dest/(key+".json")
        if not p.exists():
            save(p,runner.evaluate(r,prep[span[r["concept"]]],g(bank[key]),center,scale,geo["radius"],args.layer))
        if i%8==0:
            print(i+1,len(selected),key,flush=True)
    save(folder/"complete.json",dict(records={p.name:sha(p) for p in sorted(dest.glob("*.json"))},n=len(selected)))


if __name__=="__main__":
    main()
