#!/bin/bash
# RLG00. Smoke test first; the full run starts only if it passes. score.py refuses a GPU that is in use.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/mnt/local/i_Angus/mai-latent-venv/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -u score.py 0 1 --smoke > smoke.log 2>&1 || { echo SMOKE_FAILED > status.txt; exit 1; }
echo SMOKE_OK > status.txt; sleep 4
CUDA_VISIBLE_DEVICES=0 $PY -u score.py 0 2 > run0.log 2>&1 & A=$!
CUDA_VISIBLE_DEVICES=1 $PY -u score.py 1 2 > run1.log 2>&1 & B=$!
wait $A; a=$?; wait $B; b=$?
echo "FINISHED $a $b" > status.txt
