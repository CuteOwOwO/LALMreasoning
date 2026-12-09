# v024 從單一音訊表示讀出描述，直接檢查四點的距離順序

2026-12-09，父版本 v006/v021/v022。事前方案。全程留在 audio。v021 的圖不足以回答「A 文字與 A 叫聲是否最遠」，也未直接檢驗原先整批以外的向量能否被解讀。本版不將幾何或辨識當成推理可用性的證據。

1. 固定 Qwen2-Audio-7B-Instruct revision 0a095220c30b7b31434169c3086508ef3ea5bf0a 的前綴 anchor 第 31 層、4096 維。v006 test 每個模板編號各九種動物；同一編號內任取兩種，使用兩段真實叫聲與對應兩個文字。主指標是未降維、未扣來源均值的歐氏距離，另報 cosine distance。每個四點組報六條邊。每個 A 都輪流當主角，檢查 (i) A 文到 A 聲比 A 文到 B 文更遠，(ii) A 文到 A 聲比 A 文到 B 聲更遠，(iii) 這條對應邊為全組嚴格最遠，(iv) 配對總距離比交叉錯配小。逐組保留結果；如有平手不計嚴格不等式。固定列第一組 cat/cow 作非挑選案例；若嚴格反例存在另列按順序第一個。216 個重疊四點組用於描述，不當獨立試驗。
2. 使用 v006 已凍結的概念和來源線性 ridge 權重；僅計算 Wᵀz+b 輸出動物與來源兩個欄位，不提供樣本 ID、鄰居、波形、正解給解碼器。測 v006 test 並另抓既有 500 段 SAKURA Animal 中從未進入 v006 任一 split 的全部可用音檔，排除舊 PCM（相同取樣率／通道／解碼 float32）、重複 PCM、超過 30 秒者，報校驗與各類命中。比較同 train 來源資料庫的原始歐氏 1NN，以及只以 train 文字為庫的 1NN。舊版已用過此資料集做過其他研究，這裡的留出指未用於 v006 擬合探針或選層，非全新錄音資料集。無模型訓練、無超參調整。正解依既有 metadata，非聽覺人工複核。
3. 另取舊樣本各類第一個 test 錄音做萃取相容性核對。合成一秒靜音、440 Hz 正弦、固定 seed 白噪音作非動物反例，仍照相同規則盲解碼，檢驗封閉九類解碼器的限制。此處沒有可靠的未知類／自然分布檢定，不為空間中任意座標捏造精確語義。輸出程式接受單個 .npy 向量，描述範圍只到動物與來源。實際權重 hash、環境、manifest、命令和結果於執行後追加。

## 完成結果

216 組均為同模板、不同動物的留出四點，A、B 輪流作錨共有 432 個方向。這些組合共用點及概念。「對應邊為全組最遠」的統計是兩條對應邊任一嚴格最大。

| 條件 | 原始歐氏 | cosine distance |
|---|---:|---:|
| A 文到 A 聲遠於 A 文到 B 文 | 432/432 | 432/432 |
| A 聲到 A 文遠於 A 聲到 B 聲 | 432/432 | 432/432 |
| A 文到 A 聲遠於 A 文到 B 聲 | 38/432 | 41/432 |
| 四點六邊中對應邊嚴格最遠 | 4/216 | 6/216 |
| 正確兩對總距離小於交叉兩對 | 215/216 | 214/216 |

固定第一個 cat/cow 組中，貓文→貓聲 145.33、貓文→牛文 66.89、貓文→牛聲 156.87。第一個歐氏嚴格反例是 hen_30/rooster_30；公雞文字→公雞聲 159.92，其餘五邊介於 67.23 與 157.25。證據否定「原始距離越近必然越同義」的強命題。固定候選來源、比較正確相對錯配時，距離仍然常帶有資訊。[逐組六邊](quartets.json) · [各種計數與案例](summary.json)。邊陣列依 ids 的上三角列優先排列。

針對單點，從未進入 v006 三個 split 的 173 個新自然聲向量皆與舊 972 個向量不同。9 個重萃取 parity 點均與舊 fp16 anchor 逐值相同。凍結讀取器動物 171/173、來源 173/173；錯例 dog→frog、cat→dog。全來源 train 歐氏最近鄰 169/173，只用 train 文字庫 154/173。沒有聲稱線性方法顯著優於所有距離方法。原 v006 test 三來源 162 點的概念／來源為 161/162、162/162。靜音被判為 cow、440 Hz 音判 dog、白噪音判 frog，三者均被歸到 sound；沒有未知類別或完整語意保證。動物命中來自同一資料集的九個已知類，部分只有四個新例；PCM 去重仍無法保證不同原始錄音。數值分數是 ridge 輸出，不是校準機率。

## 執行紀錄與下一步

Qwen GPU 只用 RLG99 第 3 卡，啟動前 4 MiB、0% 利用率、無占用該卡的運算程序。torch 2.8.0+cu128，transformers 4.57.1。沒有使用 RLG00。命令均在此版本資料夾執行，萃取迴圈 23.6 秒。[環境與 SHA256](runtime.json) · [資料來源](manifest.json) · [逐點預測](predictions.json) · [單點解碼工具](decode.py)

```sh
env CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 /home/i_Angus/angus_MAI/.venv-research/bin/python -u extract.py > extraction.log 2>&1
OPENBLAS_NUM_THREADS=2 /home/i_Angus/angus_MAI/.venv-research/bin/python analyze.py > analysis.log
OPENBLAS_NUM_THREADS=2 /home/i_Angus/angus_MAI/.venv-research/bin/python decode.py points/new_0.npy
```

下一步以 v025 的可測聲學屬性檢查是否能描述同一動物不同片段。若要研究更自由的文字描述，需要同一表示介面與人工核對的音訊描述對，並用內容最小改動與未知音源檢驗。概念方向的研究可參考 [Kim 等人的 TCAV](https://proceedings.mlr.press/v80/kim18d)，本輪讀取器只有線性分數，沒有使用其梯度敏感度測試。
