"""Run the balanced corpus in resumable shards on one GPU."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.append(str(next(HERE.parent.glob("v038_*"))))
from engine import Runner,V6,save,sha
from tasks import PAIRS,bank,kernel_bank

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only",action="store_true")
    args=parser.parse_args()
    start=time.monotonic()
    qs={f"{j}":list(bank(p)) for j,p in enumerate(PAIRS)}
    qs["kernels"]=list(kernel_bank())
    runner=Runner([Path(__file__),HERE/"tasks.py",HERE/"protocol.md"])
    save(HERE/"queries.json",qs)
    prep={j:runner.prepare(q) for j,q in qs.items()}
    out=HERE/"records"
    out.mkdir(exist_ok=True)
    meta=HERE/"runtime.json"
    if meta.exists():
        assert json.loads(meta.read_text())["hashes"]==runner.meta["hashes"]
    else:
        save(meta,runner.meta)
    pair_of={a:str(i) for i,cs in enumerate(PAIRS) for a in cs}
    rows=[r for r in map(json.loads,(V6/"manifest.jsonl").read_text().splitlines())
          if r["concept"] in pair_of and r["item"]>=18]
    assert len(rows)==432
    controls=[(j,dict(sample_id=f"control_{a}_{v}",concept=a,modality="text",
                     text=f"This is a {a}." if v==0 else f"The animal represented here is a {a}."))
              for a,j in pair_of.items() for v in (0,1)]
    controls += [(str(j),dict(sample_id=f"blank_{j}_{i}",concept="blank",modality="text",
                              text="" if i==0 else "There is an animal."))
                 for j in range(4) for i in (0,1)]
    controls.append(("kernels",dict(sample_id="kernels",concept="blank",modality="text",text="")))
    inputs=controls if args.controls_only else [*controls,*[(pair_of[r["concept"]],r) for r in rows]]
    for i,(j,r) in enumerate(inputs):
        dest=out/(r["sample_id"]+".json")
        if not dest.exists():
            save(dest,runner.score(r,prep[j]))
        if i%8==0:
            print(i+1,len(inputs),r["sample_id"],int(time.monotonic()-start),flush=True)
    marker="controls" if args.controls_only else "complete"
    save(HERE/(marker+".json"),dict(records={p.name:sha(p) for p in sorted(out.glob("*.json"))},
                                   seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    main()
