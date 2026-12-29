#!/bin/bash
# RLG00. Voxtral recognised only 23% of the 44.1 kHz recordings, so repeat it with the same 16 kHz files the other models get. The first run is kept in voxtral/.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in $(seq 1 900); do grep -q ALL_DONE status16.txt 2>/dev/null && break; sleep 10; done
mkdir -p rerun16 && cp score16.py manifest.json rerun16/ && cd rerun16
sed -i 's#^HERE = .*#HERE = Path(__file__).resolve().parent.parent#; s#out = HERE/(model#out = HERE/"rerun16"/(model#' score16.py
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=0 /mnt/local/i_Angus/mai-latent-venv/bin/python -u score16.py voxtral > voxtral.log 2>&1
echo "voxtral16 FINISHED $?" >> ../status16.txt
