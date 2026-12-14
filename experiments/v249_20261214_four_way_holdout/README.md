# v249 四選一規則訊號的保留說話者驗證

父版本 v248。19 位保留說話者，沿用四句同講者真實錄音、各錄音配正反候選順序。測 ABCD 以及四個位置全部重映射的九種規則。主指標沿用 v248。各條件記四字母 logits 及全詞表首選。音訊與原逐字稿文字分開推論，問句與規則前後交換。完整設計見 [PLAN.md](PLAN.md)。

## 已核對的前三個模型

下表使用音訊。正確率分母是 1,368 道完全重新映射的題。非預設首選只在三個非預設字母中排名，機會值為 33.3%，平手等分。

| 模型與格式 | 問句先答對 | 規則先答對 | 規則先非預設首選 | 規則先指定字母 logit 優勢 |
| --- | ---: | ---: | ---: | ---: |
| Omni-3B 原句 | 1,289 | 55 | 41.8% | +0.087 [0.071, 0.103] |
| Omni-7B 原句 | 1,293 | 171 | 46.4% | +0.584 [0.543, 0.624] |
| Voxtral 原句 | 1,226 | 156 | 38.9% | +0.068 [0.052, 0.085] |
| Omni-3B 改寫規則先 | 未測 | 15 | 51.2% | +0.464 [0.434, 0.495] |
| Omni-3B 反序列舉規則先 | 未測 | 0 | 38.6% | +0.099 [0.086, 0.111] |

Omni-3B 反向列舉規則條款時，整組 1,368 題皆選了原本的預設字母，指定字母仍有相對分差。這個條件使用完整測試組，不依模型輸出挑題。改寫規則時，九種映射全部維持預設首選的題組共 1,215 筆，非預設首選 48.5%，描述性效果較大。相對地，Omni-7B 原格式同樣子集是 33.2%，不能從整體的 46.4% 推及始終答錯的題。純文字原格式也有提示順序效應，Voxtral 文字規則先出現許多不符合單字母格式的輸出。機制和語音特有性仍須另測。

本檔先登記已核對的 Omni 與 Voxtral 核心條件。Voxtral 新提示、Qwen2-Audio 與 AF3 後續測試需以實際完成資料為準。

## 命令

在 RLG00，GPU 設備核對後執行。權重 revision、hash、GPU、程式與資料 hash 均在各輸出資料夾的 runtime.json。Voxtral 啟動需既有依賴路徑。

```sh
cd experiments/v249_20261214_four_way_holdout
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=/mnt/local/i_Angus/mai-latent-venv/bin/python
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u run.py omni --suite --output omni
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u run.py omni7b --suite --output omni7b
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u run.py voxtral --suite --output voxtral
python3 analyze.py
```
