# v256 新說話者、新提示與完整規則驗證

父版本 v248/v255。LibriSpeech test-other 的 16 位新說話者，每人四句真實錄音、兩種候選排列、24 個完整映射。先六位校正，後十位測試。排除 v208、v209、v240、v248 的說話者。每段測試錄音只用四個固定循環規則估計錄音平均，主要評估其餘六個全重映射。每條規則偏移由六位校正說話者估計。完整設計見 [PLAN.md](PLAN.md)。

| 語音條件 | 原生答對／480 | 雙重中心化 | 只扣錄音 | 四校正規則外推規則偏移 | 先辨識再外部映射 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Omni-3B 改寫 | 4 | 391 | 232 | 261 | 480 |
| Omni-3B 新提示 | 0 | 343 | 273 | 301 | 480 |
| Omni-7B 原句 | 70 | 343 | 246 | 258 | 480 |
| Omni-7B 新提示 | 0 | 301 | 259 | 266 | 480 |

主要校正四個條件都改善。Omni-3B 的改寫增加 80.6 個百分點，依說話者配對區間 [+75.4,+85.4] 個百分點。新提示以原提示的校正說話者平均估計規則偏移時，3B 與 7B 分別為 306、284/480。只從四種規則外推時，各測試規則沒有參與任何平均校正，但結果下降。校正普通映射為 75、68、76、78/80。外部映射用普通映射的四候選分數辨識位置，依照題目規則計算字母，能在本資料取得 480/480。此高分使分析聚焦在模型已保留且能影響答案分數的訊號。

同一原生入口重用 v248 音訊處理，快取比較與最後提示位置投影核對寫在各資料夾。RLG99 產生音檔，RLG00 GPU 0 跑 3B，GPU 1 跑 7B。固定權重、雜湊、環境在各條件 runtime.json。v257/v258 同一流程收集，狀態以另兩個版本記錄。資料與輸出見 [manifest](manifest.json)、[彙總](summary.json)。

```sh
python3 experiments/v256_20261215_centering_new_speakers/material.py /mnt/local/i_Angus/lalm_reasoning/pitch_worlds/test-other-mapping.tar.gz
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=/mnt/local/i_Angus/mai-latent-venv/bin/python
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u experiments/v256_20261215_centering_new_speakers/run.py omni
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u experiments/v256_20261215_centering_new_speakers/run.py omni7b
python3 experiments/v256_20261215_centering_new_speakers/analyze.py
```
