# v126 Omni-3B 重跑 v121 原班表

2026-12-12 台北，事前設計。父版 v121、v122。逐 byte 沿用 v121 題本，包含 220 段、11 類別對、三路輸入、靜音、獨立辨識與全量欄列序。用 Qwen2.5-Omni-3B revision f75b40e3da2003cdd6e1829b1f420ca70797c34e、BF16/SDPA、單筆計分，seed 繼承題本 1211212。與 v121 7B 原輸出比較。報整批、各自與兩模型共同認得的子集。同模型三路六題候選正解機率均至少 .90 列入認得，另取真聲／文字辨識概率差不超過 .05 的雙模型共同子集。

主要比較跨模型是否都有更多「錯事件、對班別」且真聲切換事件的連續對數勝算變動比文字／TTS 小。數值分模型量，並按類別對群聚重抽 5,000 次。數字用來比行為走勢，模型分數尺度可能不同。位置方向透過同一輸入換兩列檢查，分真聲、文字、TTS、靜音。同一任務出現共通模式，仍限於這兩個同家族模型。v125 是 7B 的另題診斷。本輪不調整題本。

```sh
cp ../v121_20261212_shift_table_error_analysis/manifest.json manifest.json
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u ../v122_20261212_intro_and_query/run_batches.py . omni 0 1 > omni.log 2>&1
python3 analyze.py
```
