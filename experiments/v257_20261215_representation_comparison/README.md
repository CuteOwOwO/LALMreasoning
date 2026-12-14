# v257 同內容、不同答案符號與輸入模態

父版本 v253/v256。Omni-3B、v256 的同一句錄音及候選排列，沿用同一改寫文句及規則語意。更換四字母為 WXYZ、數字或 KQMV。ABCD 與 WXYZ 同時測原語音與逐字稿純文字。校正與評估切分都沿用 v256，四個符號組各估各自的規則偏移。每列分母 480。

| 表示 | 原生答對 | 校正後 | 只扣錄音或文字 | 先辨識再外部映射 |
| --- | ---: | ---: | ---: | ---: |
| 音訊 ABCD | 4 | 391 | 232 | 480 |
| 音訊 WXYZ | 158 | 408 | 163 | 468 |
| 音訊 1234 | 9 | 410 | 261 | 480 |
| 音訊 KQMV | 131 | 414 | 142 | 258 |
| 文字 ABCD | 9 | 335 | 222 | 474 |
| 文字 WXYZ | 158 | 356 | 157 | 474 |

四組音訊的最大與最小原生差距為 32.1 個百分點，校正後為 4.8 個百分點。文字測試使用語音校正者估計規則項時，ABCD 與 WXYZ 為 306/480 及 288/480。相同的分析可在文字看到，多模態可比較，但未建立語音專有效應。新比較僅一個模型及四組符號。各符號獨立估計偏好，差距縮小屬這套多次推論校正的觀察。KQMV 的普通映射首選比其他標籤弱，解讀避免將四組直接視為等價的基礎辨識能力。計分、切分及逐位置詳見 [summary.json](summary.json)。

資料於 v256 同一 Omni-3B 程序收集。GPU 0 上同一模型版本、16 位說話者與校正規則。可重用 v256 的 audio ABCD 推論，僅重跑其他標籤與模態。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v256_20261215_centering_new_speakers/run.py omni --subset representations
python3 experiments/v257_20261215_representation_comparison/analyze.py
```
