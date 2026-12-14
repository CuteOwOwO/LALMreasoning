# v227 Qwen2-Audio 的雙錄音文字路徑

2026-12-14 台北。沿用 v226 的雙錄音逐字稿比對題和同一批六個開發來源對、16 個留出來源對，改用凍結 Qwen2-Audio-7B-Instruct。兩個播放順序及兩種 A/B 映射。前處理走 v225 原生處理。保留音訊 K/V 乾淨原版，只在指定窗口讓所有位置、最後位置、或音訊後的前文讀反向供體。比較原版和全層供體端點，並量 native 與 decoder 重播的差別。

固定五個等寬窗口起點 4、9、14、19、至多 24。以開發組的「只換前文」平均分差最往反轉的窗口選定，先封存選擇，再看留出組。前文與直接讀取的差以所有排列平衡分差量，並分開報全詞表首選與首選兩端都答對的翻轉。因 Qwen2-Audio 的固定字母偏好可能令後者樣本少，同時算四排列後的來源方向。

## 執行

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v227_20261214_qwen_word_routing/measure.py experiments/v227_20261214_qwen_word_routing qwen2_audio pair
OPENBLAS_NUM_THREADS=1 python3 experiments/v227_20261214_qwen_word_routing/analyze.py experiments/v227_20261214_qwen_word_routing
```

原始結果、模型及資料雜湊和視窗封存寫入 qwen2_audio/。

## 完成結果

32 位留出說話者形成 16 個來源對、64 個播放順序與字母映射排列。原始兩方向的合成分差各 16/16 正確，全詞表首選各 43/64。開發六對選定第 9–13 層，與 v226 的 Voxtral 雙錄音窗口相同。在 22 個兩個乾淨方向都答對的排列中，全部位置可直接讀反向音訊時 21 個改答，只讓前文讀時 19 個改答，只讓最後位置讀時 0 個改答。四排列合成方向上，只讓前文讀也使 15/16 個來源對朝反向，只讓最後位置讀為 0/16。全 64 版的前文效果比直接末尾讀取多 2.50586 分差，16 對配對 bootstrap 95% 區間 [1.97749,3.03430]。

全原版與全層供體端點逐批精確驗收。留出首批的 native 至 decoder 重播候選最大差為 .125，四題詞表首選一致。在本版所有比較使用重播同一評分。這裡的證據是知道哪個錄音說了指定語句，與音高比較分開判讀。[完整分析](summary.json)
