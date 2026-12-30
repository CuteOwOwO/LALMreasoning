#!/bin/bash
# RLG00. Audio Flamingo 3 again, one recording at a time (half on each GPU), then the one-at-a-time check of the other three models.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
PY=/mnt/local/i_Angus/mai-latent-venv/bin/python; R=/mnt/local/i_Angus/lalm_reasoning
go() { g=$1; shift; X=; [ $1 = audio_flamingo3 ] && X=$R/af3_7d4bae6/deps; n=$(echo "$*" | tr -d ' -'); PYTHONPATH=$X CUDA_VISIBLE_DEVICES=$g $PY -u one.py "$@" > one_$n.log 2>&1; echo "$* FINISHED $?" >> status_one.txt; sleep 5; }
( go 0 audio_flamingo3 0 2; go 0 qwen2_audio --check ) & ( go 1 audio_flamingo3 1 2; go 1 omni7b --check; go 1 omni --check ) & wait
echo ALL_DONE >> status_one.txt
