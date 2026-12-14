# v224 跨模型音高基線與原生輸出驗收

2026-12-14 台北。比較 v209 同一批 32 位 LibriSpeech 說話者的 ±500 cents、兩種錄音順序與兩種 A/B 映射。模型使用 Qwen2-Audio-7B-Instruct 0a095220c30b7b31434169c3086508ef3ea5bf0a 和 Mistral Voxtral-Mini-3B-2507 3060fe34b35ba5d44202ce9ff3c097642914f8f3。沿用 v209 音高問句與答案映射內容，各用原生對話包裝。權重不訓練。兩段音檔檢查 SHA 與實際音訊 token 進入序列。採接續字母 A/B 的下一 token 分差，另報全詞表首選及候選單 token 的空白變體。主門檻為每個強方向至少 22/32 位的四排列合成方向正確。後續介入窗口應在另一批開發素材重新定位，再以此批做確認。

Qwen 使用本地既有 snapshot。Voxtral 只下載 Transformers 用的兩個 safetensors 分片及必要配置，安裝獨立 mistral-common 依賴。執行前分別驗證 GPU 可用、記錄版本與資料/模型 SHA。基線比較目的在確認跨模型機制實驗的前提。

## 結果

完成各 256 個排列。聲學門檻以每位說話者的四排列分差判定；表中首選正確率則是單次、全詞表首選。

| 模型 | −500 正確方向 | +500 正確方向 | 單次首選正確 |
|---|---:|---:|---:|
| Omni-3B（v209） | 24/32 | 26/32 | 170/256 |
| Qwen2-Audio-7B | 14/32 | 13/32 | 128/256 |
| Voxtral Mini 3B | 5/32 | 7/32 | 127/256 |

Qwen2-Audio 首選 B 252/256。Voxtral 也幾乎固定首選同一字母。合併有無空格兩種候選 token 後，Qwen 兩向各 15/32，Voxtral 8/32、9/32。兩種外部模型的每個輸入都確認有兩段音訊 token，並已完整產出 A/B logits。低乾淨基線限制後續機制實驗的解讀。v225 補做使用一樣輸入通道的逐字稿匹配對照。

RLG00 實際執行，原始結果隨各模型資料夾。Voxtral 另用獨立依賴路徑安裝 `mistral-common[audio]==1.8.8`，沿用既有 Torch 與 Transformers 4.57.1。只下載官方 Transformers 兩個分片、配置和 tokenizer，沒有下載另外一份合併權重。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v224_20261214_cross_model_pitch_baseline/measure.py qwen2_audio
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v224_20261214_cross_model_pitch_baseline/measure.py voxtral
OPENBLAS_NUM_THREADS=1 python3 experiments/v224_20261214_cross_model_pitch_baseline/analyze.py
```

[分析](summary.json) · [Qwen 輸出與環境](qwen2_audio/) · [Voxtral 輸出與環境](voxtral/)
