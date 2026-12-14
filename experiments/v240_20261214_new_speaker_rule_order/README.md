# v240 新說話者與改寫規則的驗證

2026-12-14 台北。凍結 v238 的完整交叉與計分。在 LibriSpeech dev-clean 和 test-clean 排除 v208/v209 使用過的說話者。每位新說話者取兩段不同逐字稿，配成同聲線的題目，聽者須依語句內容而非說話者對上候選。優先取讀完整且 1.75–3.5 秒的單聲道短句，無改音高、語速或音量。固定依說話者和 FLAC 路徑排序取材，在模型推論前封存。可用的新說話者全納入，目標最多 64 對。以原句及預先固定的改寫句各測，同題型驗證 Voxtral、Omni、Qwen2-Audio、AF3。主要統計同 v238，以獨立說話者配對重抽。對兩種規則都無聲音效應的模型，以辨識基線區分弱訊號與映射失效。

資料庫為 [LibriSpeech](https://www.openslr.org/12/)，CC BY 4.0。用 FLAC 無損解碼為 16 kHz PCM，保存來源路徑、音檔 hash 和逐字稿。

## 完成結果

共 32 位與 v208/v209 無重疊的說話者。每位的兩段不同語句來自同一位說話者，每個模型各 1,024 次原生作答。AF3 逐段編碼，避免 v230 核對過的跨樣本對齊問題。

| 模型 | 原句，問句先／規則先 | 改寫，問句先／規則先 |
| --- | ---: | ---: |
| Voxtral | 32/32 ／ 0/32 | 9/32 ／ 0/32 |
| Omni-3B | 32/32 ／ 0/32 | 0/32 ／ 0/32 |
| Qwen2-Audio | 4/32 ／ 0/32 | 0/32 ／ 0/32 |
| Audio Flamingo 3 | 1/32 ／ 0/32 | 9/32 ／ 0/32 |

表中分子為兩種候選順序下，交換規則都使音訊分差依正確方向翻轉的來源數。原句規則先時，持續偏向第一候選的來源數依序為 30、32、28、32，對應全詞表首選答對 132、128、113、128/256。原句問句先答對分別為 224、222、137、195/256。改寫與位置存在明顯的提示依賴。二選一詞句分差能反映候選辨識，未直接量測完整無候選逐字稿。詳見 [summary.json](summary.json) 和各模型的逐題 JSONL。

```sh
OPENBLAS_NUM_THREADS=1 python3 experiments/v240_20261214_new_speaker_rule_order/material.py /mnt/local/i_Angus/lalm_reasoning/pitch_worlds/dev-clean.fast.tar.gz /mnt/local/i_Angus/lalm_reasoning/pitch_worlds/test-clean.tar.gz
CUDA_VISIBLE_DEVICES=INDEX OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v240_20261214_new_speaker_rule_order/measure.py MODEL --wording original
CUDA_VISIBLE_DEVICES=INDEX OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v240_20261214_new_speaker_rule_order/measure.py MODEL --wording paraphrase
python3 experiments/v238_20261214_candidate_mapping_factorial/analyze.py experiments/v240_20261214_new_speaker_rule_order/MODEL-WORDING
```

RLG00 GPU 0 為 Voxtral，需 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages`。GPU 1 依序執行 Omni-3B、Qwen2-Audio 與 AF3，AF3 使用 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps`。第一次素材準備遇到 Python 3.10 缺少 hashlib.file_digest，改用串流雜湊後重新產生，資料規則相同。
