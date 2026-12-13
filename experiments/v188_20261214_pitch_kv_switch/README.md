# v188 音高證據在後續層被換掉，答案會往哪邊走？

2026-12-14，父版 v182。凍結 Qwen2.5-Omni-3B。先用 4 個訓練來源做實作驗收，再以全部 64 個 left/right 來源重現 v182 的音高單軸 51/64。重現後才開始確認性掃描。維持原版 prompt、A/B 代號、音檔、BF16 SDPA 與 FP32 輸出頭。X 為 hl/ll，反向供體 Y 為 ll/hl，同向供體 C 為 hh/lh。兩種播放順序和兩種 A/B 映射窮舉，Y 由各自播放順序重新進模型。先核對 C 的 pitch 方向及 F0 診斷。所有 test 資料原樣保留。

介入從零開始計數，第 j 層在 j ≥ k 時只覆寫兩段音訊位置投影後、RoPE 前的 K、V。供體由未介入的 forward 捕捉。原輸入的 Q、非音訊位置與 residual 照原計算迭代，會有上游 X 的文字狀態與後續供體 K/V 混合。對齊檢查包含 processor token IDs、attention mask、audio mask（兩段）、位置編碼與非音訊 input embeddings。每層均核對兩個投影執行一次。單筆預檢先看形狀與端點，固定正式 batch=8，每批 2 個來源 × 4 種排列，以 v182 的 hidden 和輸出頭計分。以同一 batch 乾淨重複的最大誤差作端點誤差上限。X 換 X 的驗收固定掃各 k（正式 batch 的前兩個 train 來源），另在測試每批核對 k=0、L 與中間 k 的同源。端點若不過停止，不掃 test 中間層。若 k=0 時音訊 residual 不等也可在因果文字 attention 下重現供體文字答案，此命題只要求兩組的初始文字、位置和已替換的 K/V 一致。

主指標逐來源綜合四排列 S(k) = (d00 − d01 − d10 + d11)/4，d 是 FP32 logit(A) 減 logit(B)。不因 Y 翻轉標記。2,000 次以來源為單位且沿用同一重抽索引估各 k 的配對點狀 95% 區間。X、Y、C 報完整曲線。另逐層報限制於乾淨 X/Y 都答對且首選相反的排列下，實際首選變成 Y 的比例，明列全體分母 256 與入選數。主圖保留全部 64 個來源。若 Y 轉成反方向且 C 保持同向，代表被換掉的後續音訊 K/V 能改變答案。k 同時改變換掉的層數與位置，混合狀態也可能干擾運算。曲線不能定位決定完成的時間。C 也有不同時長、F0 與音質，不能排除所有分布差異。兩端點是實作驗收。

相關工作的差別。Chen et al. 以正常對靜音材料做文字狀態恢復。Cho et al. 以邊阻斷音訊與答案的路徑。Wang 的視覺干預替換影像對文字答案位置的貢獻。本版用雙向、都有效的音高證據做已對齊的音訊 K/V 替換。

對照原始來源。[Chen 等](https://www.isca-archive.org/interspeech_2026/chen26k_interspeech.pdf) 做的是音訊融合 causal tracing。[Cho 等](https://arxiv.org/abs/2609.04637) 用注意力阻斷分離音訊和答案選擇。[Wang](https://arxiv.org/abs/2612.08358) 的 C3 直接替換答案位置收到的影像貢獻。本版對所有能注意音訊的 query 生效，允許其他文字 token 先接收 Y 的訊息再傳到答案位置。這個干預不能單獨識別答案位置直接讀音訊的比例。

## 重現

事前設計見 [PLAN.md](PLAN.md)。使用 v182 既有 WAV 和 manifest。先以 [measure.py](measure.py) 產生正式評分用的對齊快取和乾淨參考，再由兩個程序各掃一半區塊。中間快取 `inputs/*.pt` 不加入 git，已完成 checkout 可直接用原始 JSONL 重算分析。以下命令在 repo root 執行，GPU 使用 RLG00。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v188_20261214_pitch_kv_switch/measure.py preflight > experiments/v188_20261214_pitch_kv_switch/preflight.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 experiments/v188_20261214_pitch_kv_switch/analyze.py clean
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v188_20261214_pitch_kv_switch/measure.py sweep0 > experiments/v188_20261214_pitch_kv_switch/sweep0.log 2>&1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v188_20261214_pitch_kv_switch/measure.py sweep1 > experiments/v188_20261214_pitch_kv_switch/sweep1.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 experiments/v188_20261214_pitch_kv_switch/analyze.py
```

腳本保留 v182 的輸出詞表、完整 next-token 比較及評分。執行前核對原始權重 SHA-256、所有 WAV、processor token ID 與輸入位置。固定 batch=8（每批兩個來源，每來源四排列），沿用 v182 的 FP32 重算輸出頭。端點測的數值容差以同一批乾淨 FP32 logits 重複執行的誤差為上限。結果資料會記錄每一筆音高比較的來源、播放順序、映射、供體、k、FP32 A/B logits 與詞表首選。

首次 preflight 在 32 個批次完成端點後、寫基線之前停止。舊 JSON 的來源欄名為 `id`，對照程式誤讀為 `source`。原 [日誌](preflight.log) 保留。修正後以 `measure.py recover`（同上 GPU 與執行環境，另存 [recover.log](recover.log)）重用全部 32 個已對齊的輸入檔，徹底重跑端點與乾淨基線。所有端點零誤差，單筆 K/V 形狀為 `[1,74,256]`，每個音訊 span 為 37 tokens，總深度 36 層。

[基線統計](clean_summary.json) 正向 51/64，與 v182 的正負號逐來源皆一致。四種排列合成分差相對 v182 最大差 .02960，候選 logit 最大差 .14920，四筆全詞表首選不同。v182 的八筆批次混了音高與快慢問句；本版八筆批次全部是音高，這個差異可能來自批次與 BF16 運算。本輪介入相對自己的乾淨參考評分，對照組與介入組批次相同，並核對各子程序的乾淨參考。乾淨 Y 與反序的 X 候選 logit 逐題完全相同。C 正向 55/64，共 61 個可估 F0 的來源全部保留正確音高順序。加快後高音的 F0 變動絕對值中位數 6.46 cents，低音 11.74 cents，皆小於 C 兩段 F0 差的中位數 499.97 cents。

## 完成結果

2026-12-14 完成。GPU 0、1 的詳細資訊、實際模型 revision、權重、程式、題本雜湊和軟體版本分別在 [preflight runtime](runtime_preflight.json)、[recover runtime](runtime_recover.json)、[GPU 0 sweep runtime](runtime_sweep0.json) 和 [GPU 1 sweep runtime](runtime_sweep1.json)。兩台 GPU 的本版程序均正常退出。其他專案程序期間另占用同卡，讓部分批次較慢。兩個掃描程序各重驗 16 批，全部重現預存乾淨分數與首選。單筆、四個訓練來源、正式層掃的所有端點最大絕對誤差均為 0。

每種供體有 64 來源 × 4 排列 × 37 個 k，總共 18,944 筆介入輸出。乾淨參考有 768 筆。全部層的分數、點狀 95% 配對 bootstrap 區間及選擇翻轉保存在 [curve.csv](curve.csv) 與 [summary.json](summary.json)。逐題是 [clean.jsonl](clean.jsonl)，以及 [偶數批](sweep_0/) 和 [奇數批](sweep_1/) 下分批 JSONL。[audit.json](audit.json) 保存預檢、基線與端點。依使用者補充不另外製圖。

| 保留層數 k | Y 的平均 S [95% 區間] | C 的平均 S | Y 改選 Y | C 改選 Y |
|---:|---:|---:|---:|---:|
| 0 | −.1012 [−.1464, −.0652] | +.1216 | 110/110 | 16/110 |
| 18 | −.0905 [−.1349, −.0533] | +.1230 | 102/110 | 17/110 |
| 19 | −.0842 [−.1261, −.0475] | +.1234 | 102/110 | 19/110 |
| 20 | +.0009 [−.0194, +.0182] | +.1214 | 56/110 | 20/110 |
| 21 | −.0061 [−.0249, +.0104] | +.1194 | 61/110 | 16/110 |
| 22 | +.0570 [+.0331, +.0824] | +.1053 | 15/110 | 7/110 |
| 24 | +.0937 [+.0572, +.1382] | +.1011 | 7/110 | 5/110 |
| 36 | +.1012 [+.0652, +.1464] | +.1012 | 0/110 | 0/110 |

單次首選可翻轉的分母 110，涵蓋 256 個排列中的 43.0%。X、Y 在全排列各答對 180/256，C 188/256。按題算翻答不使用四排列合成分差。反向供體維持到 k=19 仍能可靠翻轉平均分差；k=20、21 靠近零，彼此有非單調起伏；k≥22 正向平均分差的點狀區間均高於零。C 的平均 S 在 37 點都維持正值；這個控制提高了證據方向的可辨識性，仍不能消除乾淨 K/V 與混合 Q 的不一致。

掃描能檢驗模型會不會繼續從音訊位置取用後來換入的證據。即使後段換音無效，早先文字位置仍可保存音高訊息，再到之後才形成選擇。這輪同時改變覆寫的起點及總層數，也改變所有 query 能讀的音訊 K/V。下一版在固定同樣層數、且窗外 K/V 都鎖定為 X 的條件下比較早中晚層，以縮小兩個解釋。
