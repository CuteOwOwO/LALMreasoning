#!/usr/bin/env bash
set -euo pipefail
cd /home/i_Angus/angus_LALM
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
research_python=/home/i_Angus/angus_MAI/.venv-research/bin/python
"$research_python" -u experiments/v006_20261209_trimodal_geometry/run.py extract > experiments/v006_20261209_trimodal_geometry/extraction.log 2>&1
"$research_python" -u experiments/v006_20261209_trimodal_geometry/analyze.py > experiments/v006_20261209_trimodal_geometry/analysis.log 2>&1
