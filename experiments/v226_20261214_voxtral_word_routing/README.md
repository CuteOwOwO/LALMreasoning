# v226 跨家族測試 Voxtral 的雙錄音內容傳遞

2026-12-14 台北。v225 Voxtral 的雙錄音短句配對正控制 64/64。保持該詞句配對問題和原生雙錄音 template，沿用 v203 的局部 K/V 供體和三個讀取位置條件。12 位 v208 dev-clean 說話者依固定順序成六對，用於找窗。32 位 v209 test-clean 說話者成 16 對，持出入選窗口。X/Y 只對調兩段錄音播放順序，句子目標、列印映射和提示不變。每個來源對測兩種順序及兩種映射，音訊 SHA、token 位置、非音訊 embeddings 須吻合。

開發時預先掃 4–8、9–13、14–18、19–23、24–28 五個等寬窗口，選只讓音訊後非最後位置直接讀反向音訊時，平衡 A/B 分差下降最大的窗口。持出比較全部位置、只最後、只音訊後非最後三種效果。全層全位置使用乾淨供體應精確重現供體。乾淨 X/Y 與無干預端點也需核對。主要報告所有來源對的分差與來源對 bootstrap 區間，翻答率以乾淨 X/Y 全詞表首選均正確為分母。這個驗證旨在檢查同樣的介入設計能否在不同家族、不同聲學任務觀察文字中介，與原音高任務分開。

## 完成結果

2026-12-14 台北，RLG00 GPU 1。用 v208 的六組說話者配對從五個預先指定窗口選第 9–13 層，再在 v209 的 16 組與 64 種排列確認。乾淨 X、Y 的全詞表首選逐題跟著錄音對調，64/64 雙對符合分析條件。持出結果如下。

| 第 9–13 層讀取反向音訊的位置 | 改答 | 朝反向的平均分差位移 |
|---|---:|---:|
| 全部位置 | 59/64 | 6.21289 |
| 只最後作答位置 | 0/64 | −.00977 |
| 只音訊後、最後作答以前的文字 | 59/64 | 6.19141 |

文字條件比最後位置直接讀取多 6.20117 分差，16 組配對 bootstrap 95% 區間 [5.70703, 6.69141]。在試驗所用的最後位置，直接音訊 K/V 固定為原版時，反向證據仍能經前文改答。此結果使用 Voxtral 的逐字稿匹配，與 Omni 的音高比較在任務上有差，不能僅用模型差異解釋窗口早晚。

原生 v225 整模型和本版預先取 embeddings、走文字解碼器捷徑的 64 個首選完全一致，單一候選 logit 最大差為 .25。v226 內部的原始路徑及全層供體端點逐批 logit 誤差為零。數據使用 v226 內部的配對分差，與 v225 原生 logit 的差異分開紀錄。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v226_20261214_voxtral_word_routing/measure.py
OPENBLAS_NUM_THREADS=1 python3 experiments/v226_20261214_voxtral_word_routing/analyze.py
```

[窗口選擇](selection.json) · [完整分差與區間](summary.json) · [模型與資料雜湊](runtime.json)
