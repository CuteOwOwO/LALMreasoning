# v231 逐筆音訊編碼後重算 AF3 的音高基線

2026-12-14 台北。以 v225 的音檔對、音訊串接 0.4 秒停頓、A/B 問句、AF3 模型與 Transformers 版本做成對重算。移除會錯位的多音檔批次，只允許原生 processor 與模型每次處理一筆。所有資料與模型原封不動。先跑 64 個逐字稿對照、再跑 256 個 ±500 cents 音高排列。主門檻沿用 v225 音高兩方向各至少 22/32 個說話者的四排列合成方向正確。前版 AF3 分數以此版更正。

## 完成結果

固定音檔、提示、原生 processor 與模型，改成一段音訊一次原生 forward。逐字稿正控制從舊批次 32/64 變為 **62/64**，來源對的四排列方向為 16/16。音高單次首選為 **136/256**。標準 A/B 分差兩向的四排列方向正確為 20/32 及 18/32，未通過事前主門檻；合併有無前導空白的候選屬次要分析，為 22/32 及 24/32。結果限於 AF3 原生的一段串接格式，兩音檔仍由 0.4 秒靜音區隔。v225 的 AF3 原始批次數字以本版更正。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v231_20261214_af3_isolated_baseline/measure.py
OPENBLAS_NUM_THREADS=1 python3 experiments/v231_20261214_af3_isolated_baseline/analyze.py
```

[與原批次的同題比較](summary.json)
