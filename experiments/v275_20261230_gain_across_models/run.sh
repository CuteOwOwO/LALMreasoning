#!/bin/bash
# RLG00. One GPU per queue; each model must pass a smoke test before its full run. The loader refuses a GPU that is in use.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/mnt/local/i_Angus/mai-latent-venv/bin/python; R=/mnt/local/i_Angus/lalm_reasoning
queue() { g=$1; shift; for m in "$@"; do
  case $m in voxtral) X=$R/voxtral_3060fe3/.venv/lib/python3.10/site-packages;; audio_flamingo3) X=$R/af3_7d4bae6/deps;; *) X=;; esac
  if PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u score.py $m --smoke > $m.smoke.log 2>&1; then sleep 5
    PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u score.py $m > $m.log 2>&1; echo "$m FINISHED $?" >> status.txt
  else echo "$m SMOKE_FAILED" >> status.txt; fi; sleep 5; done; }
queue 0 qwen2_audio omni7b & queue 1 voxtral audio_flamingo3 & wait; echo ALL_DONE >> status.txt
