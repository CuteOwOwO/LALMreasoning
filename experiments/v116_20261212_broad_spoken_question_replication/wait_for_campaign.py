"""Start replication only after the independent detached primary campaign releases both GPUs."""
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
        if status["state"]=="complete":
            break
        if status["state"]=="failed":
            raise RuntimeError(status["reason"])
        if time.time()-status["updated"]>120:
            raise RuntimeError("Primary controller heartbeat is stale")
        time.sleep(15)
    subprocess.run([sys.executable,"-u","controller_broad.py"],cwd=HERE,check=True)

if __name__=="__main__":
    main()
