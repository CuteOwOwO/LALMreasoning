# v120 Omni-3B 的指令對照

事前設計，2026-12-12。父版 v112/v119。與 v119 同一批來源、題本、seed 與計分；補齊 3B 尚未測的中性前言、反問 TTS 目標及帶選項 TTS。從 v119 manifest 的 parent 索引核對原始題目並重用相同的舊作答，只有實質改動的題目新算。重現 v119 的同一差中之差，只改前言後如果差距仍存在，說明原前言不足以單獨解釋。若變動很大，報模型特定的交互作用。比較前言只支持整句改寫的行為效應。保留同源探索的限制。

Qwen2.5-Omni-3B，原實驗 revision f75b40e3da2003cdd6e1829b1f420ca70797c34e，沿用原 BF16/SDPA 單題計分程式、ESC-50 來源與已核對的資產。RLG00 檢查 GPU1 可用後在本目錄執行 `CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py`，再以 `python3 ../v119_20261212_qwen2_audio_rule_transfer/analyze.py .` 統計。狀態：設計完成，待執行。

### 2026-12-12 暫停

使用者希望先討論實驗方向。已終止本版 GPU worker。保留 832/2112 個完整區塊內的作答紀錄，其中 680 筆沿用舊作答。未完成分析，這批依題型／音段數排序的局部輸出不適合估計整體效應。
