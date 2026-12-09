# 配對聲音、文字與規則題：後續探索

2026-12-09。這是 [首輪 smoke](../audio_access_smoke/REPORT.md) 後的診斷，並重算先前 SAKURA 結果。主要結論：**先前資料顯示可觀察的文字／音訊行為落差，但本次新造規則題未通過文字控制，尚不能判定表徵機制。**

## 新一輪測試：設計

Qwen2-Audio-7B-Instruct，固定 revision `0a095220c30b7b31434169c3086508ef3ea5bf0a`；凍結，bf16，RTX 3090，Transformers 4.57.1。使用本機 SAKURA Animal 的 cat、dog、rooster 每種前三個 **SHA 不同**錄音，來源原始錄音是否獨立沒有查證；TTS 只有 `flite` `slt` 一種聲音。此 9 段音檔與之前 SAKURA 有重疊，並非獨立 benchmark。

9 個共同問題：一題辨識、四種一步任意映射、四種兩步任意映射。每一題對三個概念使用完全相同的文字規則與選項，三個概念對應的正確選項恰好涵蓋 A、B、C，因此同一題的答案不能用固定選項得到全對。每個概念三段聲音，共 81 筆概念／題目／音檔；文字和 TTS 的同一個概念／問題在 3 個音檔之間實際是重複計算結果，不能當成 81 個獨立觀察。條件有文字、TTS、原動物聲、相同長度靜音。種子 `20261210`。

結果是生成前第一位置 A/B/C **單 token logits 的受限 argmax**，同時記錄完整詞彙的 greedy 首 token。這並非自由生成的完整答案。文字控制先於音訊執行；每個規則題若要作為可鑑別的題，須三個概念的文字條件都選對，且 greedy 首 token 等於該題選項。後續仍跑了所有條件，是為了診斷失敗，沒有將失敗題當成符合實驗標準的有效測試。未做 held-out 評估或訓練。

## 新一輪結果

| 題型 | 文字 | 語音 | 動物聲 | 靜音 |
|---|---:|---:|---:|---:|
| 辨識 | 9/9 | 9/9 | 9/9 | 3/9 |
| 一步規則 | 24/36 | 18/36 | 23/36 | 12/36 |
| 兩步規則 | 15/36 | 15/36 | 15/36 | 12/36 |

辨識的 9/9 涵蓋 9 段 hash 不同的動物聲；文字／語音各只有 3 個不同輸入。靜音依賴題目和選項，仍能碰巧答對；辨識只有一種問題格式。

**所有 8 題規則題都沒通過三概念文字控制。**兩步規則中，文字版 36 筆裡有 27 筆（實際為 12 種文字輸入中的 9 種，各重複三次）真實 greedy 首 token 是 `Based`，不是 A/B/C，因此受限 argmax 尤其不適合充當自由生成答案。36 筆的文字／動物聲雖然都在相同的筆數上答對、答錯，無法從此推論它們的表徵等價或推理能力等價。一個共同問題下，不同答案應跟著概念改變；兩步題大多沒有做到。

一步題文字看似比語音多 6/36，但至少包含對三個不同音檔重複的同一語音／文字問題，且四題全部未通過嚴格文字反事實控制；這不能作為可靠模態落差估計。這輪沒有實作 activation patch、embedding 探針或正式推理能力評估。

## 先前 SAKURA 原始結果的配對重算

另使用既有 `2026_MAI_Final_Project/results/T1/judgements/`：Qwen2-Audio 逐題自由生成，由 Qwen2.5-14B-Instruct 評分，並套用既有最終人工裁決（Animal `cow40.wav` 判錯）。這是對既有實驗資料的重新分析，**不是這次新跑模型**。單跳為選擇題，文字多跳的 prompt 直接以正確標註給出 `The animal making the sound is {label}.`；因此文字答案具 oracle 標註優勢。

全部 Animal 500 筆，單跳音訊答對 455 筆。固定這個先前單跳答對的子集，以相同 sample_id 配對多跳文字與音訊：

| 在固定 455 筆中 | 音訊多跳對 | 音訊多跳錯 | 合計 |
|---|---:|---:|---:|
| 文字多跳對 | 241 | 100 | 341 |
| 文字多跳錯 | 26 | 88 | 114 |
| 合計 | 267 | 188 | 455 |

所以這個固定子集中，文字 341/455 = 74.9%，音訊 267/455 = 58.7%；文字對／音訊錯 100，反向 26。整體 500 筆則是文字 380/500、音訊 295/500。這些數字與 T1 報告按既有人工裁決的 Animal 行一致；配對次數從同一份原始判決重算。

這提供「選擇題的單跳辨識成功仍可伴隨多跳文字／音訊落差」的觀察，不足以證明兩種多跳運行時可用資訊完全等價：單跳是不同問題，答對可能借助選項或猜測；文字提供標註，聲音有雜訊及額外資訊；SAKURA 有題意／答案與評分限制，14B 模型 judge 也可能犯錯。題目與音檔來源不是已知完全獨立樣本，本報告不給過度精確的 bootstrap 結論，也不推廣到新資料或所有聲音。

## 可重現檔案

- `questions.json`、`manifest.jsonl`：題目、共同選項、來源與 hash。
- `predictions.jsonl`、`text_controls.json`、`summary.json`、`metadata.json`、`run.log`：新測試逐筆原始分數、完整詞彙前五個 token、控制與執行資訊。
- `sakura_existing_pairs.jsonl`、`sakura_existing_counts.json`：既有 T1 的配對重算；保留模型回答、題目和標籤，便於人工檢查。
- `run.py`、`analyze.py`、`analyze_sakura_existing.py`：產生與分析程式。來源資料及權重是本機絕對路徑；輸入資產沒有另行下載。

```bash
cd /home/i_Angus/angus_LALM
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
 /home/i_Angus/angus_MAI/.venv-research/bin/python -u experiments/audio_access_balanced/run.py
/usr/bin/python3 experiments/audio_access_balanced/analyze.py
/usr/bin/python3 experiments/audio_access_balanced/analyze_sakura_existing.py
```

模型由首輪測試載入過，這輪約 41.2 秒、peak allocated 16,887,433,216 bytes；時間不能當通用效能數字。

## 後續設計

先改善文字控制，而不是掃更多音訊或訓練模型：實際生成完整答案並解析，或先以低歧義的自然知識題／較簡單的規則測試格式；針對同一問題的所有概念做平衡反事實，讓文字、語音都能可靠跟著輸入改變。需固定與人工核對資料與評分，在未用於篩選的錄音來源、問題模板及概念驗證。確認存在可重複的同題文字／音訊落差後，再做有同模態、錯概念與噪音控制的因果介入，並以 probe、狀態幾何和答案變化交叉分析；正確文字 donor patch 可能直接注入答案，不能單獨證明模型原本已持有等價資訊。
