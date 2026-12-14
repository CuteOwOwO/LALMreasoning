# v246 同一頭數比例的交棒恢復

2026-12-14 台北。沿用 v234 的開發排序、v233 已選四層窗、v209 的 16 個保留錄音對。各模型按照窗內 query heads 比例 3.125%、6.25%、12.5% 開放入選頭，取最接近的整數且至少一個。各組加入 4 組同層同數量的隨機頭，排序與隨機種子先固定，保留全關及整窗恢復端點，報相對完整交棒及相對整窗兩種分差恢復率。不同窗口與家族的指標屬比較，未獨立控制模型大小。另以 v237 同一作法補 Omni-3B 和 Qwen2-Audio 的短問句、選項與其他前文讀取路徑。

## 完成結果

v237 的後段 Q/M 控制補齊 Omni-3B 與 Qwen2-Audio。在各自固定的四層交棒窗，只開回含候選逐字稿的 M，可追回窗內分差的 94.2% 與 73.1%，全詞表改答分別 12/64、20/62。短問句 Q 的恢復比為 0.31%、0.18%。v237 的 Voxtral 與 AF3 對應 M 比例為 91.1% 與 72.7%。

| 模型 | 窗內頭數 | 開回頭數 | 恢復完整傳遞分差 | 恢復四層窗分差 |
| --- | ---: | ---: | ---: | ---: |
| Omni-3B | 64 | 4 | 72.0% | 77.7% |
| Voxtral | 128 | 8 | 87.6% | 98.1% |
| Qwen2-Audio | 128 | 8 | 44.5% | 84.3% |
| Audio Flamingo 3 | 112 | 7 | 50.5% | 71.8% |

表定 6.25% 的頭。12.5% 頭在四模型均追回窗內效應的至少 97%。包含窗口之外的完整分差分母時，模型差異依然在。這些結果顯示絕對頭數與窗外貢獻都會影響 v234 的模型間比較。Voxtral 12.5% 的恢復超過全窗，屬帶符號的合成效應。所有已選比例與同層隨機頭的配對區間見 [summary.json](summary.json)。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v246_20261214_normalized_head_handoff/measure.py qm MODEL
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v246_20261214_normalized_head_handoff/measure.py heads MODEL
python3 experiments/v246_20261214_normalized_head_handoff/analyze.py
```

`qm` 僅對 Omni 與 Qwen2-Audio 執行。`heads` 四模型均執行。Voxtral 需 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages`，AF3 用 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps`。

## Voxtral 聲學頭也傳遞作答規則

沿用 v243 的受體、無關錄音供體、整層及鄰位控制。只開回 v234 事先選出的四顆聲學頭即可恢復 0.222 logits 的規則效應，約為全層 0.267 的 83%。四組同層同數量的隨機頭平均為 −0.002。四個入選頭相比隨機組的增益為 0.224 [0.165, 0.297]。全層端點與 v243 結果重現。這是相同模型、題型和 16 對錄音內的路徑重用證據。指標為在兩段相反音訊下交換供體末尾規則的分差差中差，整體答對率的修復仍有限。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v246_20261214_normalized_head_handoff/rule_heads.py
python3 experiments/v246_20261214_normalized_head_handoff/analyze.py
```
