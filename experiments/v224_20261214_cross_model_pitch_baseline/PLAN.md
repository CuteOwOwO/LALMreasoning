# v224 跨模型音高基線與原生輸出驗收

2026-12-14 台北。比較 v209 同一批 32 位 LibriSpeech 說話者的 ±500 cents、兩種錄音順序與兩種 A/B 映射。模型使用 Qwen2-Audio-7B-Instruct 0a095220c30b7b31434169c3086508ef3ea5bf0a 和 Mistral Voxtral-Mini-3B-2507 3060fe34b35ba5d44202ce9ff3c097642914f8f3。沿用 v209 音高問句與答案映射內容，各用原生對話包裝。權重不訓練。兩段音檔檢查 SHA 與實際音訊 token 進入序列。採接續字母 A/B 的下一 token 分差，另報全詞表首選及候選單 token 的空白變體。主門檻為每個強方向至少 22/32 位的四排列合成方向正確。後續介入窗口應在另一批開發素材重新定位，再以此批做確認。

Qwen 使用本地既有 snapshot。Voxtral 只下載 Transformers 用的兩個 safetensors 分片及必要配置，安裝獨立 mistral-common 依賴。執行前分別驗證 GPU 可用、記錄版本與資料/模型 SHA。基線比較目的在確認跨模型機制實驗的前提。
