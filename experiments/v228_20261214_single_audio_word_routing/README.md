# v228 三模型的原生單錄音逐字稿比對

2026-12-14 台北。Audio Flamingo 3 的原生 processor 每題接收一段音訊。使用 v208 開發六組與 v209 留出 16 組來源對，每個原始來源的中性音檔擇一送入。文字列出兩段可能的逐字稿，交換 A/B 映射，平衡哪個來源送進音訊。使用 AF3、Qwen2-Audio、Voxtral 三種模型，提示相同任務、各用原生封裝。全程凍結。AF3 採 BF16 模型與補齊 3,000 個音訊 feature 幀的原生前處理，保留真實長度遮罩。

用 v227 相同的音訊位置干預、五段掃描、端點驗收與獨立留出判準。五層窗口不超過各模型的深度。只在留出兩個乾淨輸入以四排列平均分差均至少 12/16 來源方向正確時解讀聲學路徑；若失敗仍保留逐筆結果作診斷。同時比較前文與最後位置的有向位移，報全詞表翻答率及來源對 bootstrap。這個任務讓三個模型接受同樣的聲音證據，與 v227 的兩錄音比較不同。

## 執行

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v227_20261214_qwen_word_routing/measure.py experiments/v228_20261214_single_audio_word_routing audio_flamingo3 single
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v227_20261214_qwen_word_routing/measure.py experiments/v228_20261214_single_audio_word_routing qwen2_audio single
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v227_20261214_qwen_word_routing/measure.py experiments/v228_20261214_single_audio_word_routing voxtral single
OPENBLAS_NUM_THREADS=1 python3 experiments/v227_20261214_qwen_word_routing/analyze.py experiments/v228_20261214_single_audio_word_routing
```

## 完成結果

全部使用同樣的原生單錄音任務，16 個留出來源對、64 個平衡排列。

| 模型 | 乾淨兩向各單次正確 | 選定層 | 雙端點正確的排列 | 只讓最後讀反向 | 只讓前文讀反向 |
|---|---:|---|---:|---:|---:|
| Qwen2-Audio | 63/64 | 9–13 | 62 | 0/62 | 54/62 |
| Voxtral | 64/64 | 9–13 | 64 | 0/64 | 38/64 |
| AF3 | 32/64 | 14–18 | 0 | — | — |

Qwen2-Audio 與 Voxtral 各在兩方向 16/16 個四排列合成分差方向正確。前文相比最後直接讀音訊，多朝反向移動 10.17773 [95% CI 9.19426,11.11528] 及 6.72266 [6.09165,7.31445]。AF3 各 9/16，未過 12/16 的門檻，處理與重播驗收通過。AF3 前文相對末尾的分差差異 .04297，區間跨零。在 v229 用原生轉寫前綴與首分歧 token 另做診斷。[模型別原始資訊](summary.json)

2026-12-14 更正。此版本 AF3 的短錄音 native 批次具有音訊向量錯位問題；不據其輸出判讀模型能力或路徑。Qwen2-Audio、Voxtral 不使用此 AF3 前端，結果仍可解讀。AF3 同資料以逐筆音訊編碼重新驗證於 v230。
