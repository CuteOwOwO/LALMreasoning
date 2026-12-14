# v235 跨模型的 Q/M 聲學衝突與加法

2026-12-14 台北。固定 v228/v230/v232 的單錄音詞句問題和每個模型既有的第一階段窗口。在 16 個留出錄音對，每題有兩個文字選項；X、Y 提供支持相反文字選項的不同真人錄音。Z 是同題選項都未列出的第三段真人錄音，從下一個錄音對固定取得。三個世界的原始音長與 decoder token 對齊。把 X 和 Y 當兩種可讀音訊，讓 Q 問句和 M 選項只在第一階段窗口分別取得兩種聲學證據。使用原本 Z 輸入。先封存四個個別效果、基準與四個聯合預測，再執行雙路控制及聯合條件。以兩個反向證據組合作主比較，單路決勝與不介入為基線。在所有模型都使用真正聲學反事實，報 RMS 分差殘差及說話者對配對重抽。額外記錄兩個文字區段在第一階段終點的 hidden state 變化，並與整段原生替換在同一層同一位置造成的變化比較。這是局部相對尺度，不證明落在或離開模型的線性區。

## 完成結果

四模型各 16 個留出來源對、64 個排列。每模型先雜湊封存 256 筆預測，再做等量的聯合 forward。衝突條件每個模型 128 筆。Q 與 M 音訊均可逐路獨立指定，原始 Z 為另外一段真人錄音。

| 模型 | Q 單路分差 RMS | M 單路分差 RMS | 加法 RMSE | 較強單路 RMSE | 加法 vs. 較強單路首選吻合 |
|---|---:|---:|---:|---:|---:|
| Omni | .0559 | 1.9864 | .0595 | .0664 | 128 vs. 128 |
| Voxtral | .3501 | 4.4195 | .5168 | .3395 | 118 vs. 120 |
| Qwen2-Audio | .2241 | 5.6956 | .2780 | .2509 | 120 vs. 122 |
| AF3 | .1712 | 3.2415 | .2902 | .2395 | 128 vs. 128 |

四模型均以含逐字稿的 M 位移較大。Omni、Qwen2-Audio 的加法相對較強單路 MSE 差區間跨零，Voxtral、AF3 每對重抽區間支持較強單路。Q 或 M 遭介入後，該段在第一階段末的 hidden-state RMS 變化約為自然供體相對 Z 的 .41–.83，非完全消失。這是相對自然配對的尺度；logit 大小與此相對尺度均不直接測量局部曲率。v236 附加測正文把逐字稿移到問句與前後位置對調的影響。

Qwen2-Audio、AF3、Omni 的同供體、聯合兩區段結果逐位符合單供體兩區段驗收。Voxtral 的原版執行先完成，端點及封存均通過，v236 另外驗收 Voxtral 同供體聯合位置實作。Qwen2-Audio 乾淨兩向 63/64，其餘新記錄的 Omni、AF3 兩向均 64/64；Voxtral 的相同乾淨題在 v228 64/64。

在 RLG00 執行 `CUDA_VISIBLE_DEVICES=INDEX OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v235_20261214_cross_model_lexical_composition/measure.py MODEL`。Voxtral、AF3 依賴環境沿用 v233。分析 `OPENBLAS_NUM_THREADS=1 python3 experiments/v235_20261214_cross_model_lexical_composition/analyze.py`。[全模型數據和信賴區間](summary.json)
