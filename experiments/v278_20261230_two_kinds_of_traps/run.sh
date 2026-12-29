#!/bin/bash
# RLG00. Waits for v277, then two queues. The loader refuses a GPU that is in use. Omni-7B is slowest and has GPU 0 to itself.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/mnt/local/i_Angus/mai-latent-venv/bin/python; R=/mnt/local/i_Angus/lalm_reasoning; W=../v277_20261230_words_switch_sounds_fade/status.txt
for i in $(seq 1 700); do grep -q "FINISHED\|FAILED\|NEVER" $W 2>/dev/null && break; sleep 10; done; sleep 5
one() { g=$1; m=$2; X=; [ $m = audio_flamingo3 ] && X=$R/af3_7d4bae6/deps
  if PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u score16.py $m --smoke > $m.smoke.log 2>&1; then sleep 5
    PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u score16.py $m > $m.log 2>&1; echo "$m FINISHED $?" >> status.txt; else echo "$m SMOKE_FAILED" >> status.txt; fi; sleep 5; }
( one 0 omni7b ) & ( one 1 omni; one 1 qwen2_audio; one 1 audio_flamingo3 ) & wait
echo ALL_DONE >> status.txt
