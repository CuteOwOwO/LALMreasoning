import json
import re
from pathlib import Path
HERE=Path(__file__).resolve().parent
def parse_name(text):
    s=text.lower().strip().strip(" .'\042\n!?")
    return re.sub(r"^(a|an|the) ","",s)
def parse_choice(text):
    s=text.strip()
    m=re.match(r"^\(?([AB])\)?(?:[.:,)]|\s|$)",s,flags=re.I)
    if not m or len(set(re.findall(r"\(([AB])\)",s.upper())))>1:return None
    return m[1].upper()
def main():
    rows=list(map(json.loads,(HERE/"responses.jsonl").read_text().splitlines()))
    assert len(rows)==99 and len({(r["arm"],r["question"]) for r in rows})==99
    out={}
    for arm in sorted({r["arm"] for r in rows}):
        rs=[r for r in rows if r["arm"]==arm]
        names=[parse_name(r["reply"]) for r in rs[:3]]
        answers=[parse_choice(r["reply"]) for r in rs[3:]]
        def hits(word):
            return sum(a==r[word] for a,r in zip(answers,rs[3:]))
        out[arm]=dict(names=names,choices=answers,hits_as_kettle=hits("kettle"),hits_as_mallet=hits("mallet"),
                      unparsed=sum(a is None for a in answers))
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))
if __name__=="__main__":main()
