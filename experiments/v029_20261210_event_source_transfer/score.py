import json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
def parse(s):
    m=re.match(r"^\s*\(?([ABC])\)?(?:[.:,)]|\s|$)",s.strip(),re.I)
    return m[1].upper() if m else None
def main():
    rows=[json.loads(s) for s in (HERE/"new_answers.jsonl").read_text().splitlines()]
    assert len(rows)==17*15 and len({(r["arm"],r["q"]) for r in rows})==len(rows)
    out={}
    for a in sorted({r["arm"] for r in rows}):
        out[a]={}
        for f in ("rule","knowledge"):
            rr=[r for r in rows if r["arm"]==a and r["family"]==f]
            out[a][f]=dict(n=len(rr),hits=sum(parse(r["answer"])==r["key"] for r in rr),
                         unparsed=sum(parse(r["answer"]) is None for r in rr))
    (HERE/"behavior.json").write_text(json.dumps(out,indent=2)+"\n")
    print({a:[v[f]['hits'] for f in ('rule','knowledge')] for a,v in out.items()})
if __name__=="__main__":main()
