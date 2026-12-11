# v081 — 1,000 組自然輸入的語意與推理地圖

- 日期／父版本：2026-12-11（Asia/Taipei）；v064/v068/v071/v080。
- 狀態：完成；下方保留執行前設計與工程紀錄。[結果](RESULTS.md)
- 問題：自然形成、辨識信心相近的表示，能否在未見規則上有不同表現？可否事前預測哪些位置更好用？

## 本版改動與資料

不改權重、不旋轉或縮放 hidden states。從既有 ESC-50 固定 revision 中，事前選定 25 個較能明確描述的類別，每類全部 40 段，共 1,000 段真聲；每段配一個類別描述文字及其 TTS，共 3,000 次自然輸入。類別選擇不看本輪模型結果。原有四動物亦包含其中，可另列為先前接觸過的子集，不能視為全新複現。

caption 是用資料集類別寫出的類別描述，**不是人工逐音檔細節標註**。40 種事前固定句型含常見來源／聲音用詞；不添加音量、場所、順序等未知事實。文字與 TTS 逐字相同。flite 四種 voice 在每個 fold 內交錯，避免 voice 等於 split。這能測「解決類別條件規則所需的資訊近似」，無法證明完整聲學資訊相同，也不是 1,000 個獨立文字語意。

模型沿用 Qwen2.5-Omni-3B，revision `f75b40e3da2003cdd6e1829b1f420ca70797c34e`；本模型 decoder 維度實際是 **2,048**，不是使用者提到的 4,096。以原生模態標記、位置、token 數運算，BF16／SDPA，無訓練。大型媒體與向量存 `/mnt/local/i_Angus/lalm_reasoning/v081`，小型原始行為輸出存本版。

## 事前固定評估

每點兩個辨識問法，四個概念候選的順序逆轉，記候選條件機率、全詞表機率、原始 logits；另做一個無選項自由描述。每類的三個干擾類由固定索引位移決定。自由描述的詞典只是保守稽核，不能代替人工判讀。

推理用臨時紀錄分配：兩個明確不同事件分配給兩個姓名，詢問本輸入該由誰負責；正反分配均測。四組名字／措辭，共八題，每次正確答案隨輸入類別與分配一起改變。第 0/1 組為開發規則，第 2/3 組為留出規則。每個類別另以四種固定純文字描述測格式；各組至少 90% 才合格，至少兩組、且一組留出合格，才解讀推理。blank 與等長靜音測先驗；所有臂全部計分，事後不能只留下 audio 輸的問題。

fold1–3 訓練輔助預測器，fold4 驗證選正則，fold5 封存測試；同 `src_file` 不可跨 split。固定 5 個類別（索引 4,9,14,19,24）不參與主預測器訓練，另報概念留出泛化。文字句型按索引分 fold，與音檔配對共享 split；不把重複 caption 當獨立來源。

辨識匹配需兩問均正確、正類機率至少 .75；兩向量在兩題四選機率的最大 TV <= .05，全詞表正類機率差 <= .05、正類 log odds 差 <= 1。候選順序先還原到概念順序。主要比較同錄音三路；另在同概念同 fold 的自然點中，依辨識 signature 尋找跨錄音嚴配。選配只看辨識、不看推理，測試集以來源一對一貪心去重。單個翻轉兩邊正確 margin 都 > .25 才列為強例；報配對來源數、概念數、勝敗與未過門比例。

主效應：嚴配後留出規則的正確率差與正解 logit margin 差，按 ESC 原始來源群聚 bootstrap 2,000 次；若 < 30 個原始來源或 < 5 個概念，稱覆蓋不足。跨錄音分析屬次要。置信區間未排除零就不聲稱穩定優勢。不存在符合匹配也保留為負結果。

## 幾何與預測：不是靠 PCA 圖下結論

存入口 content mean、content std、共同末尾 token 在中層與末層的狀態，以及 token 數。原生序列才是模型實際接收的表示；池化向量只是有損觀測。只在 train 擬合標準化、PCA、ridge；驗證選超參數。

比較：常數、來源模態、辨識 signature + 長度 + 模態、入口向量增量、中層及末層增量。每個輸入只用開發規則作診斷；主要選點預測留出規則結果，不輸入測試推理答案。報來源群聚的誤差、同概念兩點排名，以及每組三路選點的平均正確率，對比固定最佳模態與辨識最高者。必須超過強基線至少 5 個百分點且來源 bootstrap 下界 >0，才稱找到可泛化的好用區域。否則只報描述性分布。

另外用 train 概念中心和來源中心計算訊號子空間夾角、有效秩、分來源類內散布，及 source-held-out 概念讀出。辨識機率 signature 作為行為座標，檢查同概念的多個自然落點，不能用歐氏近鄰或投影重疊宣稱完整語意等價。

## 數學定義與界線

見 [MATH.md](MATH.md)。辨識與推理的相容性是可檢驗命題；單純「都答狗」不足以證明資訊等價。觀察性自然輸入比較無法排除未量測的辨識差異，也不證明某模態普遍最佳。

## 執行紀錄、失敗與限制

精確命令、hash、資源、seed、環境由 controller/runtime 寫出；每個輸出逐項保存，可繼續未完成項目，禁止覆寫已完成輸出。模型只使用確認無 compute process 且低使用率的 GPU，跳過已有人使用的卡；本輪優先 RLG99，不需要佔用 RLG00。

大規模樣本增加自然覆蓋，並不能涵蓋整個 2,048 維空間。本版不保證發現未知概念；若找到多個表示落點，仍須區分共同類別和真正 task information equivalence。預計由 `prepare.py`、`measure.py`、`analyze.py` 執行。下一步依結果決定是否值得做更強的語意細節核驗，而非預設訓練 adapter。

### 2026-12-11 執行中工程紀錄（全量結果分析前）

準備與格式控制已完成。1000 段真聲與1000段 TTS 的檔案 SHA-256 各自也全數不同；音訊原始來源為781個。格式控制四組分別100%、100%、98.5%、100%；鳥叫與海浪的第2組未過類別內門檻，不解讀該組。pilot 使用 shard0 的前4個 train-fold 來源，12個輸入成功保存，未據此改 prompt 或門檻。

全量由 foreground controller 監督，RLG99 GPU3/2/0 各一分片；使用前已檢查空閒。shell 的背景啟動未能存活，未有其推論輸出；改以可追蹤 command session 啟動。GPU1 原有 KataGo 程序，未使用或中止。精確已執行命令如下（本版目錄）：

```sh
PY=/home/i_Angus/angus_MAI/.venv-research/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" prepare.py
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u measure.py --controls
CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u measure.py --shard 0 --shards 3 --limit 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u controller.py
```

分析程式在推論期間完成工程實作；未看 fold5 結果選 prompt、閾值或特徵。四個向量模型的主模型以 fold4 開發規則 MSE 選定，其餘只作探索，避免從測試結果挑贏家。增加 OTHER 詞表聚合的 TV 診斷以排除候選內重正規化的放大；主要配對門檻未改。`weight_hashes.json` 記實際三個權重檔 SHA-256，`report_provenance.json` 於報告完成時記最終分析程式 hash。這些工程補充不改已生成的原始模型輸出。

在全量分析前也將聲學／表面來源特徵加入非 hidden-state 的強基線：duration、RMS、zero crossing、頻譜重心／展寬、四種 TTS voice 與八個 caption 前綴句型。由 `acoustics.py` 只讀媒體計算並另存 hash；基線及所有向量模型使用完全相同的這些特徵，僅向量增量不同。這是加強替代解釋對照，不修改匹配或主要效應門檻。

### 2026-12-11 完成與分析更正

3000個自然輸入全部完成，GPU推論約14分鐘、第一輪含分析controller約16.1分鐘。fold5音訊／文字嚴配38對、35來源、13類；文字正確率高11.18點（來源群聚95% CI 7.32–15.36），6個強翻轉。聲音／TTS嚴配46對，TTS高7.61點。不同真聲嚴配50對／100來源／23類，4次翻轉全是近邊界，零強翻轉。這些是有限辨識問句下的匹配，不是完整資訊等價證明。

預測主模型由validation選為入口content std（spread）。未勝固定文字100%的基線；同模態嚴配錄音選點也未勝辨識信心。入口向量、末層向量或模式分群均不能據此稱為找到普遍的推理好區域。匹配與全部負結果見 [RESULTS.md](RESULTS.md)。

第一個長時間分析process在最後一項「同模態選點」程式完成前已載入檔案，因此當輪報告漏該段。保留 `summary_initial_20261211.json`、`RESULTS_initial_20261211.md`，重新執行 `analyze.py`，核對主要配對統計及所有原有預測數字逐項完全相同，只補同模態選點表；沒有改prompt、模型或原始預測。原始結果皆保留。

輸出稽核核對3000筆與所有原始向量hash、gold反序、來源split和有限值。為避免只剩本機快取，`pack_features.py` 把全部向量無損備份成三個 `features_*.npz`，共87,655,614 bytes，每個欄位與原始向量逐位相同；來源文件與原始向量未刪除。最初打包的驗證迴圈重複解壓大陣列，停止我們自己的打包程序後改為一次載入，復用完整的既有sound壓縮檔，無原始資料移除。`portable_features.json` 記每包hash與來源zip hash。

以下補充命令均已執行；最後 `--portable` 強制只讀備份，不依賴 `/mnt/local` 原向量，以核驗換環境後的分析可重做。這仍是同資料重算，不是新實驗。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" acoustics.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" analyze.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" pack_features.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" analyze.py --portable
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" audit.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" report.py
```

新環境只做分析需要NumPy；畫圖另需Matplotlib。可直接讀本版Git保存的JSON、三份向量備份與acoustic_style_features.json，不需要載入Omni權重或重製TTS。重新模型推論則仍需原始媒體及指定模型revision。PCA圖是有損投影，文字點的狹窄分布可能受到入口尺度與pooling影響，不能當完整語言模態邊界。

最終 `analyze.py --portable` 完整重算後，與原快取分析的整份summary JSON逐項相同；原版另存 `summary_before_portable_verification.json`，驗證與archive hashes見 `portable_verification.json`。未刪除或更名原快取。這是可攜性／工程驗證，不是新增研究證據。

可攜I/O放在analysis-only的portable.py，模型推論共用的common.py保持最初runtime記錄的相同hash，題目與推論程式沒有因封存而改動。
