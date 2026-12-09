"""Patch one frozen decoder block at the last question-free token."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V38 = next(HERE.parent.glob("v038_*"))
V41 = next(HERE.parent.glob("v041_*"))
sys.path.insert(0,str(V38))
from engine import Runner, V6, save, sha

MODES = ("sound","text","tts")


def axes():
    index={r["sample_id"]:r for r in map(json.loads,(V6/"features_index.jsonl").read_text().splitlines())}
    out={}
    for mode in MODES:
        prototypes={}
        for concept in ("dog","cow"):
            xs=[]
            for i in range(18):
                row=index[f"{concept}_{i:02}_{mode}"]
                path=row["feature_path"]
                assert sha(path)==row["feature_sha256"]
                xs.append(np.load(path)[24,0].astype(np.float64))
            prototypes[concept]=np.mean(xs,axis=0)
        d=prototypes["cow"]-prototypes["dog"]
        out[mode]=(d/np.linalg.norm(d),prototypes)
    return out


class PatchedRunner(Runner):
    @torch.inference_mode()
    def evaluate(self,row,queries,mode,c,vec,alternate):
        prefix,emb,digest=self.prefix(row)
        anchor=len(emb)-1
        block=self.lm.model.layers[23]
        result={}
        effect=[]
        for arm in ("baseline","semantic","random"):
            def patch(_, args, out):
                values=out[0] if isinstance(out,tuple) else out
                if arm=="baseline":
                    return out
                changed=values.clone()
                row_values=values[:,anchor].float()
                delta=(torch.dot(c,vec)-row_values@vec)[:,None]
                vector=vec if arm=="semantic" else alternate
                changed[:,anchor]=(row_values+delta*vector).to(values.dtype)
                effect.append((arm,delta.squeeze(1).abs().tolist()))
                return (changed,*out[1:]) if isinstance(out,tuple) else changed
            hook=block.register_forward_hook(patch)
            # Keep all query computations within Runner identical except the hook.
            # The prefix has already been merged by the public audio wrapper.
            old_prefix=self.prefix
            self.prefix=lambda _: (prefix,emb,digest)
            try:
                result[arm]=self.score(row,queries,batch=8)["answers"]
            finally:
                self.prefix=old_prefix
                hook.remove()
        return dict(id=row["sample_id"],concept=row["concept"],mode=mode,answers=result,
                    waveform_sha=digest,amplitudes=effect,anchor=anchor)


@torch.inference_mode()
def main():
    reference=axes()
    qs=[q for q in json.loads((V41/"queries.json").read_text()) if not q["step"] or (q["step"]==1 and q["group"] in (0,1))]
    assert len(qs)==6
    runner=PatchedRunner([Path(__file__),HERE/"protocol.md",V41/"queries.json",V6/"features_index.jsonl"])
    queries=runner.prepare(qs)
    rng=np.random.default_rng(20261210)
    rows=[r for r in map(json.loads,(V6/"manifest.jsonl").read_text().splitlines())
          if r["concept"] in ("dog","cow") and r["item"]>=30]
    assert len(rows)==36
    save(HERE/"runtime.json",runner.meta)
    with (HERE/"records.jsonl").open("x",buffering=1) as f:
        for i,r in enumerate(rows):
            mode=r["modality"]
            axis,prototypes=reference[mode]
            other="cow" if r["concept"]=="dog" else "dog"
            rand=rng.standard_normal(len(axis))
            rand-=np.dot(rand,axis)*axis
            rand/=np.linalg.norm(rand)
            def gpu(a):
                return torch.as_tensor(a,device="cuda",dtype=torch.float32)
            case=runner.evaluate(r,queries,mode,gpu(prototypes[other]),gpu(axis),gpu(rand))
            f.write(json.dumps(case)+"\n")
            if i%6==0:
                print(i+1,len(rows),flush=True)
    save(HERE/"complete.json",dict(records_sha=sha(HERE/"records.jsonl"),n=len(rows)))
if __name__=="__main__":
    main()
