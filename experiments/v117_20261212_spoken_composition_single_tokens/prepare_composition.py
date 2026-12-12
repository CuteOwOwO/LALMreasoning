"""Change only final names and verify single-token response labels."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
V115=next(HERE.parent.glob("v115_*"))

def main():
    data=json.loads((V115/"jobs.json").read_text())
    data["version"]=117
    for b in data["blocks"]:
        for j in b["jobs"]:
            assert j["labels"]==["Iris","Helen"]
            j["labels"]=["Joe","James"]
            j["prefix"]=j["prefix"].replace("transfers to Iris.","transfers to Joe.").replace("transfers to Helen.","transfers to James.")
    with (HERE/"jobs.json").open("x") as f:
        json.dump(data,f)
        f.write("\n")

if __name__=="__main__":
    main()
