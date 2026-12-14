# v249 四選一規則訊號的保留說話者驗證

父版本 v248。19 位保留說話者，沿用四句同講者真實錄音、各錄音配正反候選順序。測 ABCD 以及四個位置全部重映射的九種規則。主指標沿用 v248。各條件記四字母 logits 及全詞表首選。音訊與原逐字稿文字分開推論，問句與規則前後交換。完整設計見 [PLAN.md](PLAN.md)。

## 完成結果

下表使用音訊。正確率分母是 1,368 道完全重新映射的題。非預設首選只在三個非預設字母中排名，機會值為 33.3%，平手等分。

| 模型與格式 | 問句先答對 | 規則先答對 | 規則先非預設首選 | 規則先指定字母 logit 優勢 |
| --- | ---: | ---: | ---: | ---: |
| Omni-3B 原句 | 1,289 | 55 | 41.8% | +0.087 [0.071, 0.103] |
| Omni-7B 原句 | 1,293 | 171 | 46.4% | +0.584 [0.543, 0.624] |
| Voxtral 原句 | 1,226 | 156 | 38.9% | +0.068 [0.052, 0.085] |
| Audio Flamingo 3 原句 | 1,114 | 0 | 40.2% | +0.221 [0.204, 0.238] |
| Qwen2-Audio 原句 | 432 | 225 | 35.3% | +0.275 [0.230, 0.322] |
| Omni-3B 改寫規則先 | 未測 | 15 | 51.2% | +0.464 [0.434, 0.495] |
| Omni-3B 反序列舉規則先 | 未測 | 0 | 38.6% | +0.099 [0.086, 0.111] |

Omni-3B 反向列舉規則條款時，整組 1,368 題皆選了原本的預設字母，指定字母仍有相對分差。這個條件使用完整測試組，不依模型輸出挑題。改寫規則時，九種映射全部維持預設首選的題組共 1,215 筆，非預設首選 48.5%，描述性效果較大。相對地，Omni-7B 原格式同樣子集是 33.2%，不能從整體的 46.4% 推及始終答錯的題。純文字原格式也有提示順序效應，Voxtral 文字規則先出現許多不符合單字母格式的輸出。機制和語音特有性仍須另測。

Audio Flamingo 3 原句規則先的音訊組，原映射 152/152，重映射 0/1,368，全數維持預設字母，非預設首選 40.2% [38.6%, 41.6%]。文字組 2/1,368，非預設首選 40.4%，因此現象跨模型家族也跨模態。Qwen2-Audio 只有 72/152 基準音訊題能在規則先格式答對，272/1,368 題的全詞表首選不符合單字母，解讀須保留這個能力差距。Voxtral 改寫規則先時答對 178/1,368，非預設首選 44.5%，反向列舉則為 255/1,368 及 36.4%。

五模型、14 組模型與提示配置完成，保留每題輸出及 [summary.json](summary.json)。音訊的指定字母相對分差在這五模型均為正。不同模型的判讀需同時看原映射、詞彙表首選與非預設排名。AF3 用單筆音訊輸入，保留先前已核對的對齊方式。AF3 第一次權重載入時暫停並讓出 GPU 給 v250，重試後完成。Qwen2-Audio GPU 0 已跑，另一條候補命令到達時因輸出目錄已存在退出，沒有額外推論或覆寫。

## 命令

在 RLG00，GPU 設備核對後執行。權重 revision、hash、GPU、程式與資料 hash 均在各輸出資料夾的 runtime.json。Voxtral 啟動需既有依賴路徑。

```sh
cd experiments/v249_20261214_four_way_holdout
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=/mnt/local/i_Angus/mai-latent-venv/bin/python
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u run.py omni --suite --output omni
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u run.py omni7b --suite --output omni7b
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u run.py voxtral --suite --output voxtral
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u external.py audio_flamingo3
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u external.py qwen2_audio
python3 analyze.py
```
