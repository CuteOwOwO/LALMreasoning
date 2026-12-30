#!/bin/bash
# RLG00. Waits for the v283 pilots, then uses each GPU once it is free. The loader refuses a GPU that is in use.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/mnt/local/i_Angus/mai-latent-venv/bin/python; R=/mnt/local/i_Angus/lalm_reasoning; W=../v283_20261230_new_line_pilots/status.txt
one() { g=$1; m=$2; X=; [ $m = audio_flamingo3 ] && X=$R/af3_7d4bae6/deps
  if PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u answer.py $m --smoke > $m.smoke.log 2>&1; then sleep 5
    PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u answer.py $m > $m.log 2>&1; echo "$m FINISHED $?" >> status.txt; else echo "$m SMOKE_FAILED" >> status.txt; fi; sleep 5; }
until grep -q '^omni ' $W 2>/dev/null; do sleep 5; done; sleep 8
( one 0 omni; one 0 qwen2_audio ) & ( until grep -q ALL_DONE $W; do sleep 5; done; sleep 8; one 1 audio_flamingo3; one 1 omni7b ) & wait
echo ALL_DONE >> status.txt
