#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=/mnt/local/i_Angus/mai-latent-venv/bin/python
runner="$PWD/run_batches.py"
case "${1:?}" in
    0)
        count=$(find . -maxdepth 1 -name 'audio_block_*.json' | wc -l)
        test "$count" -eq 110
        cd ../v123_20261212_event_word_reinsertion
        "$p" -u captions.py > captions.log 2>&1
        "$p" freeze.py
        "$p" -u "$runner" . audio 0 1 > audio.log 2>&1
        ;;
    1)
        count=$(find . -maxdepth 1 -name 'omni_block_*.json' | wc -l)
        test "$count" -eq 110
        cd ../v124_20261212_recording_retest
        "$p" -u "$runner" . audio 0 1 > audio.log 2>&1
        ;;
esac
