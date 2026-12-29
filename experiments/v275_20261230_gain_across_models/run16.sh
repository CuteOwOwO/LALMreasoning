#!/bin/bash
# RLG00. Reruns the three models whose smoke test stopped on 44.1 kHz input. Waits for v276. AF3 tries batches first and falls back to single items if they do not match native runs.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/mnt/local/i_Angus/mai-latent-venv/bin/python; R=/mnt/local/i_Angus/lalm_reasoning; W=../v276_20261230_turn_the_volume/status.txt
for i in $(seq 1 480); do grep -q "FINISHED\|FAILED" $W 2>/dev/null && break; sleep 10; done
mkdir -p failed_44k; for m in qwen2_audio omni7b audio_flamingo3; do mv ${m}_smoke $m.smoke.log failed_44k/ 2>/dev/null; done
one() { g=$1; m=$2; shift 2; X=; [ $m = audio_flamingo3 ] && X=$R/af3_7d4bae6/deps
  if PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u score16.py $m --smoke "$@" > $m.smoke.log 2>&1; then sleep 5
    PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u score16.py $m "$@" > $m.log 2>&1; echo "$m $* FINISHED $?" >> status16.txt; sleep 5; return 0; fi
  echo "$m $* SMOKE_FAILED" >> status16.txt; sleep 5; return 1; }
( one 0 qwen2_audio ) & ( one 1 omni7b; one 1 audio_flamingo3 --batch || { mv audio_flamingo3_smoke failed_44k/af3_batch_smoke; mv audio_flamingo3.smoke.log failed_44k/af3_batch.smoke.log; one 1 audio_flamingo3; } ) & wait
echo ALL_DONE >> status16.txt
