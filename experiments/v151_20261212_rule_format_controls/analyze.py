"""Analyze matched prompts using the scoring and bootstrap from v150."""
from pathlib import Path
from runpy import run_path
import sys

HERE = Path(__file__).resolve().parent
helper = run_path(str(next(HERE.parent.glob("v150_*/analyze.py"))))

if __name__ == "__main__":
    helper["run"](HERE, sys.argv[1])
