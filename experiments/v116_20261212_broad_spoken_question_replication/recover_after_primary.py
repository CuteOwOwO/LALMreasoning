"""Proceed after the primary run, preserving its known multi-token failure."""
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
PRIMARY=next(HERE.parent.glob("v096_*"))
def main():
    while True:
        status=json.loads((PRIMARY/"status.json").read_text())
        stages=status["stages"]
        finished=all(stages[str(v)]["done"]==stages[str(v)]["total"] for v in range(96,115))
        if finished and status["state"] in ("failed","complete"):
            break
        if status["state"]=="failed":
            raise RuntimeError(status["reason"])
        if time.time()-status["updated"]>120:
            raise RuntimeError("Primary controller heartbeat is stale")
        time.sleep(15)
    # Both primary SSH processes must release their cards. The primary controller
    # publishes its terminal state only after joining both worker threads.
    subprocess.run([sys.executable,"-u","controller_broad.py"],cwd=HERE,check=True)

if __name__=="__main__":
    main()
