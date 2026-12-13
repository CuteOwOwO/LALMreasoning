# v203 音高反轉經由作答位置還是其他文字位置進入？

2026-12-14 台北，父版 v188/v194/v196。只做凍結模型、不訓練。v194 證明中間五層的音訊 K/V 可改變答案，但所有 query 都能讀。這輪固定原 64 來源、窗口 j=19–23（零起算），把能讀到同一供體的 query 按位置分開，量足夠性和條件性損失。第 j 層的非音訊鍵值照目前的混合狀態自然運算。

先由乾淨 X、Y、C 前向保存每層 RoPE 後音訊 K/V。每層鎖定原生音訊位置的乾淨 X K/V。在窗口內，選定的 query 改讀乾淨供體。對同一份當前 Q，使用原 HF SDPA scale、mask 與 GQA，在相同序列長度下分別計算 X 與供體兩組注意力，僅在指定 query 位置取供體輸出，再照原 o_proj 與 decoder 往下計算。先逐批驗證三組乾淨首選和 logits、空範圍重現鎖定 X、全部 query 重現 v194 的中段窗口，音訊 query 單獨替換應零效應。音訊 query 的訊息不能從後續原生音訊 K/V 流出，因為已全部鎖定。這個診斷涵蓋多層及位置交互作用，不能由效果可加性推論路徑獨立。

條件為 all、answer（最後位置）、other_text（全部非音訊、非最後）、after_audio（第二個音訊 span 之後的非最後）、before_or_between_audio（其餘非音訊、非最後）、audio_only。Y/C 皆測。主比較在 all 端點驗收後，以 64 個來源計 Y 的 answer/other_text 分差及同一批的 C 分差。若 answer 的區間全負且 other_text 全正，支持在本設定下作答位置單獨足以翻轉。反之支持先經其他文字也足以翻。若都未單獨翻轉但 all 翻轉，支持組合效果。附其他細分及原始兩答都對的 110 個排列翻答。以 v188 相同來源重抽 2,000 次。來源已用於挑層，這是路徑診斷，尚未重測新說話者。

完成 3,072 筆。原先未取得 GPU，在本版推論開始前停止，日誌見 [resource_race.log](resource_race.log)。改號後使用 RLG00 GPU 1，裝置前檢、SHA、環境見 [runtime.json](runtime.json)。每批乾淨 X/Y/C、全 query 還原 v194 的 Y/C 及 audio-only 的負控制均為零誤差。解碼器之外的 SDPA 原樣。本版逐題在 [results](results/)，完整區間見 [summary.json](summary.json)。

```sh
# RLG00，從 repo root 執行
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v203_20261214_pitch_query_routes/measure.py > experiments/v203_20261214_pitch_query_routes/run.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 experiments/v203_20261214_pitch_query_routes/analyze.py
```

| 可讀供體的位置 | Y 平均 S [95% 區間] | Y 改答 | C 平均 S |
|---|---:|---:|---:|
| 全部 134 個 query | −.0761 [−.1186, −.0396] | 93/110 | +.1201 |
| 最後 1 個位置 | +.1017 [+.0655, +.1465] | 2/110 | +.1023 |
| 全部非音訊、非最後 59 個 | −.0762 [−.1185, −.0397] | 99/110 | +.1198 |
| 音訊後、非最後的 33 個 | −.0733 [−.1135, −.0386] | 97/110 | +.1226 |
| 音訊前或兩段之間的 26 個 | +.0947 [+.0602, +.1388] | 3/110 | +.0994 |
| 74 個音訊位置 | +.1012 [+.0652, +.1464] | 0/110 | +.1012 |

在此窗口，音訊後的非最後 query 足以翻答。模型必須藉之後的文字計算才能把這個介入傳到答案端，因為已鎖住全部原生音訊 K/V，最後位置本身一直讀 X。這不建立在未介入過程中、其他位置必然傳遞主要訊號，也不建立每個位置的平均效應可交換。位置組數目不同。
