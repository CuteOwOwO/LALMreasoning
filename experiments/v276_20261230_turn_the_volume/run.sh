#!/bin/bash
# RLG00. Waits for the v275 queue to end, then smoke test, then both GPUs. score.py refuses a GPU that is in use.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/mnt/local/i_Angus/mai-latent-venv/bin/python; Q=../v275_20261230_gain_across_models/status.txt
for i in $(seq 1 480); do grep -q ALL_DONE $Q 2>/dev/null && break; sleep 15; done; grep -q ALL_DONE $Q || { echo NEVER_STARTED > status.txt; exit 1; }
sleep 5; CUDA_VISIBLE_DEVICES=0 $PY -u score.py 0 1 --smoke > smoke.log 2>&1 || { echo SMOKE_FAILED > status.txt; exit 1; }
echo SMOKE_OK > status.txt; sleep 5
CUDA_VISIBLE_DEVICES=0 $PY -u score.py 0 2 > run0.log 2>&1 & A=$!; CUDA_VISIBLE_DEVICES=1 $PY -u score.py 1 2 > run1.log 2>&1 & B=$!
wait $A; a=$?; wait $B; b=$?; echo "FINISHED $a $b" > status.txt
