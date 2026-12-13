# v187 合成聲線前測：直接回答與音訊向量讀取

2026-12-14 台北。父版 v186，探索性診斷。v186 已看到 Omni-3B 的跨句正答分差多數隨聲線切換移動，但成對全對未過門檻。沿用原來的 48 個語音 WAV 和 12 個區塊，不重新選樣本。問句、評分和音訊向量分析在執行本版前固定。新素材驗證需另開版本。

保持原音訊順序和窮舉、只改回答方式。對同一份跨句音訊問「Are the same two recordings spoken by the same voice?」的簡明等義句與「Are the two recordings spoken by two different voices?」，直接強制格式 Yes 或 No，不另給代號。確切同聲線問句為 “Are the two recordings spoken by the same voice?”。每個問句各 96 題，以全詞表首 token 計分，另報 FP32 頭重新計分。預設判準延用 v186：合計跨問句至少 48/96 對兩題皆對，兩種真值各至少 70%；另報每問句與 8 格全對。相反問題和正解交換可檢查模型只迎合 Yes。由於變更問句也會改變提示意義與回答空間，無法只歸因於字母代號。

音訊向量診斷用 48 段各自輸入、凍結 audio tower，取投影後進入語言模型的全部聲學 token，逐維時間均值，再計算 cosine。每個區塊把 A 句的某聲線當目標，比較 B 句同聲線與 B 句另一聲線的 cosine，兩個目標聲線均測，共 24 個配對。無需學習額外參數。通過代表這個讀取法能在本批合成語音分組，不能證明模型的回答用到了聲線。失敗不能宣稱資訊不存在。合成器聲線模型可能含頻譜或節奏差異。

## 執行與結果

完成 192 題和 48 段音訊的投影向量診斷。RLG00 GPU 1 啟動前 2 MiB、0%、無計算程序，模型同 v186，權重、軟體與程式雜湊見 [runtime.json](runtime.json)。計時 83.7 秒，不含載入及權重檔雜湊核對。程序正常退出。逐題輸出與每區塊 cosine 存在 [results](results/)。每段音訊的投影音訊 token 數等於原生 placeholder 數量。FP32 頭使用同一 BF16 隱狀態。

```sh
# RLG00，repo root
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v187_20261214_speaker_readout/measure.py > experiments/v187_20261214_speaker_readout/run.log 2>&1
# CPU，repo root
python3 experiments/v187_20261214_speaker_readout/analyze.py
```

| Omni-3B 作答方式 | 同聲線正確 | 不同聲線正確 | 兩題都對 |
|---|---:|---:|---:|
| v186 A/B，BF16 | 85/96 | 29/96 | 18/96 |
| v187 Yes/No，兩種問句，BF16 | 65/96 | 61/96 | 34/96 |
| v187 只問是否同聲線，BF16 | 36/48 | 35/48 | 24/48 |
| v187 只問是否不同聲線，BF16 | 29/48 | 26/48 | 10/48 |
| v187 Yes/No，兩種問句，FP32 輸出層 | 60/96 | 66/96 | 32/96 |

八格全對的聲線目標數 BF16 1/24、FP32 0/24。整體未通過預設配對和兩類正確率門檻。只固定問「是不是同聲線」的成績較高，須用獨立短句和聲線驗證。

投影後的音訊向量直接做 cosine 比較，24 組有 22 組更接近同聲線，平均 cosine 同聲線 .939、異聲線 .898。這個不訓練的讀取法可在本批素材找出大部分的跨句聲線配對。模型回答仍依問法而變。可用聲線相關資訊在音訊向量中可讀取，實驗沒有定位模型是否使用相同線索，也不能區分聲線音色、節奏與合成器的頻譜特徵。總結見 [summary.json](summary.json)。

A 的下一個開發節點是分開核對固定問句在新素材的辨人表現，以及同一個怪詞換人念時能否被認出。這兩個前測關心不同能力。這批四聲線及測試問句只作開發結果。
