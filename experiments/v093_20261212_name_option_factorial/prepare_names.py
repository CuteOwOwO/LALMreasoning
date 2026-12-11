"""Cross physical rule position, label identity, and answer-option order."""
from itertools import product
from pathlib import Path
import sys
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob("v086_*"))))
from prepare import V85, SEED, build, assignment, make_job

NAMES=(("David","Ben"),("Kate","Steve"),("Tony","Peter"))

def main():
    blocks=[]
    source=json.loads((V85/"manifest.json").read_text())["blocks"]
    for ident,b in enumerate(source):
        ex,ts=b["examples"],b["targets"]
        jobs=[]
        for t,order_bit,inv,reverse,options in product(range(2),range(2),range(2),range(2),NAMES):
            order=(0,1)[::1-2*order_bit]
            names=options[::1-2*inv]
            p,w=build(ex,names,order,ts[t],"text","sound")
            jobs.append(make_job(p,w,assignment(options[::1-2*reverse]),options,t^inv,t=t,
                                 order=order_bit,inv=inv,reverse=reverse,position=t^order_bit,
                                 gold_option=t^inv^reverse,name_set="/".join(options)))
        blocks.append(dict(b,id=ident,jobs=jobs))
    with (HERE/"jobs.json").open("x") as fp:
        json.dump(dict(version=93,seed=SEED,blocks=blocks),fp)
        fp.write("\n")
    print(len(blocks),sum(len(b["jobs"]) for b in blocks))

if __name__=="__main__":
    main()
