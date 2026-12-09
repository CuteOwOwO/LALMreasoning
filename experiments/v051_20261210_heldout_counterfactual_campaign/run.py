import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
V38=next(HERE.parent.glob("v038_*"))
sys.path.append(str(V38))
from engine import Runner,V6,save,sha
from tasks import PAIRS,bank


def queries(pair):
    for q in bank(pair):
        if q["family"]=="rec":
            continue
        for inv in (0,1):
            a,b=q["labels"][::(-1 if inv else 1)]
            p=f" Options: (A) {a}; (B) {b}. Answer A or B."
            yield {**q,"id":f"choice_{inv}_{q['id']}","inverse":inv,"prompt":q["prompt"]+p,
                   "stem":"The correct option is","labels":["A","B"]}


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts-root",type=Path)
    parser.add_argument("--controls-only",action="store_true")
    args=parser.parse_args()
    start=time.monotonic()
    qs={str(i):list(queries(p)) for i,p in enumerate(PAIRS)}
    assert all(len(q)==48 for q in qs.values())
    runner=Runner([Path(__file__),HERE/"tasks.py",HERE/"protocol.md"])
    out=HERE/"records"
    out.mkdir(exist_ok=True)
    meta=HERE/"runtime.json"
    if meta.exists():
        assert json.loads(meta.read_text())["hashes"]==runner.meta["hashes"]
    else:
        save(meta,runner.meta)
    save(HERE/"queries.json",qs)
    prep={j:runner.prepare(q) for j,q in qs.items()}
    pair_of={a:str(i) for i,p in enumerate(PAIRS) for a in p}
    rows=[r for r in map(json.loads,(V6/"manifest.jsonl").read_text().splitlines())
          if r["concept"] in pair_of and r["item"]>=24]
    assert len(rows)==288
    ctr=[(j,dict(sample_id=f"control_{a}_{v}",concept=a,modality="text",
                 text=f"This is a {a}." if v==0 else f"The animal represented here is a {a}."))
         for a,j in pair_of.items() for v in (0,1)]
    ctr += [(str(j),dict(sample_id=f"blank_{j}_{v}",concept="blank",modality="text",
                         text="" if v==0 else "There is an animal."))
            for j in range(4) for v in (0,1)]
    inputs=ctr if args.controls_only else [*ctr,*[(pair_of[r["concept"]],r) for r in rows]]
    for i,(j,r) in enumerate(inputs):
        if r["modality"]=="tts" and args.tts_root:
            r["waveform_path"]=str(args.tts_root/Path(r["waveform_path"]).name)
        dest=out/(r["sample_id"]+".json")
        if not dest.exists():
            save(dest,runner.score(r,prep[j],batch=12))
        if i%8==0:
            print(i+1,len(inputs),r["sample_id"],int(time.monotonic()-start),flush=True)
    marker="controls" if args.controls_only else "complete"
    save(HERE/(marker+".json"),dict(records={f.name:sha(f) for f in sorted(out.glob("*.json"))},
            seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    main()
