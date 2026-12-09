"""Apply v050 scoring without changing the record directories."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
base=next(HERE.parent.glob("v050_*"))
sys.path.insert(0,str(base))
from score import main as base_main, __file__ as scoring_file
import score

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--layer",type=int,choices=(12,24),required=True)
    args=parser.parse_args()
    score.HERE=args.root.resolve()/f"block_{args.layer}"
    assert Path(scoring_file).resolve()==(base/"score.py").resolve()
    base_main()
