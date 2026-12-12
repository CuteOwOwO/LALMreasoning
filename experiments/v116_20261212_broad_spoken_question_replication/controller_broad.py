"""Detached campaign supervisor with per-shard resumption and final CPU analysis."""
import argparse
import concurrent.futures
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
REMOTE_PY="/mnt/local/i_Angus/mai-latent-venv/bin/python"
HOST="RLG00"
START=time.time()


def progress():
    stages={}
    for v in (116,117,118):
        d=next(HERE.parent.glob(f"v{v:03}_*"))
        data=json.loads((d/"jobs.json").read_text())
        expected={b["id"]:len(b["jobs"]) for b in data["blocks"]}
        done=sum(expected[int(p.stem.split("_")[-1])] for p in d.glob("block_*.json"))
        stages[str(v)]=dict(done=done,total=sum(expected.values()))
    return stages


def status(state,**extra):
    out=HERE/"status.json"
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(state=state,updated=time.time(),elapsed_seconds=time.time()-START,
                                   stages=progress(),**extra),indent=2)+"\n")
    tmp.replace(out)


def worker(shard):
    available=sorted(int(p.stem.split("_")[-1]) for p in HERE.glob(f"worker_{shard}_*.log"))
    next_attempt=available[-1]+1 if available else 0
    for attempt in range(next_attempt,next_attempt+3):
        target=HERE/f"worker_{shard}_{attempt}.log"
        remote=f"cd {shlex.quote(str(HERE))} && CUDA_VISIBLE_DEVICES={shard} OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 {REMOTE_PY} -u measure_broad.py {shard} {attempt}"
        with target.open("x") as log:
            process=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","-o","ServerAliveInterval=15",HOST,remote],
                                   stdout=log,stderr=subprocess.STDOUT)
        if process.returncode==0:
            return
        # Runtime validation errors require examining the actual failing input.
        result=target.read_text()
        if "Traceback (most recent call last)" in result and "ensure_gpu_idle" not in result:
            raise RuntimeError(f"GPU {shard}: {target.name} failed with a reproducible model/input error")
        time.sleep(20)
    raise RuntimeError(f"GPU {shard}: exhausted SSH/resource retries")


def main():
    with (HERE/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status("running")
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                pending={pool.submit(worker,i) for i in (0,1)}
                while pending:
                    done,pending=concurrent.futures.wait(pending,timeout=15)
                    for f in done:
                        f.result()
                    status("running")
            status("analyzing")
            subprocess.run([sys.executable,"-u",str(HERE/"analyze_broad.py")],check=True)
            subprocess.run([sys.executable,"-u",str(next(HERE.parent.glob("v118_*"))/"analyze_positions.py")],check=True)
            subprocess.run([sys.executable,"-u",str(HERE/"finalize_campaign.py")],check=True)
            subprocess.run([sys.executable,"-u",str(HERE/"plot_campaign.py")],check=True)
            subprocess.run([sys.executable,"-u",str(HERE/"analyze_controls.py")],check=True)
            subprocess.run([sys.executable,"-u",str(HERE/"report_campaign.py")],check=True)
            status("complete")
        except Exception as exc:
            status("failed",reason=str(exc))
            raise

if __name__=="__main__":
    main()
