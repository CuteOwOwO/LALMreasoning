# v189 同類錄音在不同運算下有可重測的強弱嗎？

2026-12-14，台北。父版 v081、v180、v185。起點 9575d14a。v185 無法利用問句向量在同類錄音之間預測哪種同義問法更好。本版檢查換不同運算後是否出現穩定的強弱。使用凍結的 Qwen2.5-Omni-3B，v081 ESC-50 的原音、辨識和原生嵌入。固定六個類別對，類別各最多 16 個獨立錄音來源，以種子抽取。六個動物類別為 v180 的配對，另外加入六個環境類別。每個來源只取排序第一段。另有每類一個本名文字對照、每對一個五秒靜音對照以及真聲同題辨識。按來源而非檔名去重。

## 設計

每題給兩條「事件讓人領一個顏色標籤」和兩條「標籤換一個物件」。測三個不同程式。直接問目標事件的標籤，反向問另一個事件的標籤，兩步問目標事件最後換到的物件。前兩者的選項詞相同，第三個用物件詞。模型每次都看到四條規則及同一類別的輸入。兩套題本用不同顏色和物件詞，獨立提供兩種同義問法。第一步、第二步指派、答案順序各有兩種，共八格完全交叉。第一步表格行序以第二步指派平衡，第二步表格行序以第一步指派平衡，仍可能出現高階混淆。所有程式、題本、措辭同樣處理。正式分數以第一輸出 token 全詞表取 argmax，另外存兩選項 logits 並用原生末層狀態 FP32 重算輸出頭。辨識另問兩個選項次序，無兩步規則。靜音共用預測依兩個真實目標各自評分，以提供無事件資訊時的對照。

## 事前判準

* 各題本、運算、措辭先查純文字，兩套題本皆須 80% 以上，且每個題本中至少五對類別平均達 75%，否則追查該運算的題面和成分能力，原樣列完整結果。各組真聲合併辨識門檻 90%。主要看辨識兩題皆對且兩個 v081 四選辨識分數皆至少 90% 的錄音，另報不篩全部資料。辨識只是這個任務需要的部分資訊。
* 定義每來源、題本、運算、寫法的分數為正解減錯解 logit 的八格平均。原生正確率一併報出。從每個來源的三運算分數扣掉該來源平均，再扣同類同運算的均值。問法的穩定性看同題本兩問法，運算差異的可重測性看題本 A/B 的殘差相關、排序以及兩運算交叉。另報原始同類內重測與各運算分開。若有可靠交互作用，預期殘差 r ≥ .25 且按來源分層重抽區間下界大於零。交叉案例需要同類配對、兩次題本對兩種運算均方向相反，各方向的兩套題本分差均 ≥0.25。報配對數與強樣本數，不把共用來源當獨立證據。
* 預測以題本 B 和 v081 fold 5 的來源留出，超參數只用題本 A 的 folds 1–4。比較類別與運算均值、舊辨識與聲學基線、加入 v081 任務前表示的 ridge。量分差誤差與同類內的預測排序，另測去掉來源及運算主效應後的交互作用。留出來源的數量按實際分配報告。這批聲音在其他研究版本已用過。
* 負結果接續。若文字失敗先核對哪個成分與哪個讀法失敗，再用新版本消除格式混淆。若辨識通過而成分可解、組合失敗，做原音保留加事件詞，以及給中間標籤的對照。如果交互作用不重現，追查運算特異性和題本內可靠度，並驗證樣本外主效應，因果介入須有可辨認的目標與對照。所有續作獨立版本。

## 實際執行

用 12 類各 16 個來源，保留每類 fold 5 可用的全部來源，再由其餘 folds 補足至 16。保留題本與聲音 SHA-256，所有 20,580 題由題面解析後再核對正解。模型沿用 v177 相同權重，兩個 worker 逐分片核對環境與雜湊。每段先取一次原生音訊向量，批次 16 送入同一解碼器，保留實際注意力遮罩、Omni RoPE 與 BF16 hidden，間隔用逐題原生 forward 核對。首 token 的全詞表最大值為答案，A/B 的兩個分數另存。模型 revision 與執行環境見各 runtime 檔。

下列指令從本版目錄使用。推論限沒有對應產物的新目錄。GPU 0 首次嘗試被模型載入前的空閒檢查擋下，日誌保留在 run0.log。檢查原工作結束後重啟，寫至 retry0.log。GPU 1 第一次即啟動。後來另一位 agent 的工作與 GPU 0 分片曾同卡，未中斷其他工作。

```bash
python3 build.py prepare
OPENBLAS_NUM_THREADS=1 python3 analyze.py check
ssh rlg00 'cd /home/i_Angus/angus_LALM/experiments/v189_20261214_operation_matrix && nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv && nvidia-smi --query-compute-apps=pid,name --format=csv && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py 0 > run0.log 2>&1'
ssh rlg00 'cd /home/i_Angus/angus_LALM/experiments/v189_20261214_operation_matrix && nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv && nvidia-smi --query-compute-apps=pid,name --format=csv && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py 1 > run1.log 2>&1'
ssh rlg00 'cd /home/i_Angus/angus_LALM/experiments/v189_20261214_operation_matrix && nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv && nvidia-smi --query-compute-apps=pid,name --format=csv && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py 0 > retry0.log 2>&1'
OPENBLAS_NUM_THREADS=1 python3 analyze.py full
OPENBLAS_NUM_THREADS=1 python3 restricted.py
OPENBLAS_NUM_THREADS=1 python3 predict.py
```

### 設計稽核

第二張表物理行序由第一步指派直接決定，加上第二步的配對即可從目標和第二表位置推得答案。完整交叉有涵蓋映射，但未破壞物理線索，因此兩步結果可視為此題面下的表現，無法單獨證明兩步組合。另在 v191 完全獨立交叉行序。反向題失敗後，以 v190 分別核對對應事件、條件規則、提示中介及輸出。兩項追查使用新的版本資料夾。

## 結果

20,580 次完成，GPU 0 重試最後一筆 390.56 秒，GPU 1 最後一筆 337.64 秒。兩分片 30 個批次與原生逐題核對點皆同首選，FP32 選項 logit 最大誤差 0.127。沒有產生推論缺筆。首個 CPU 分析在序列化 NumPy bool 時中斷，改成原生 bool 後從相同原始輸出成功分析，未重跑推論。

| 操作 | 題本 A 文字／真聲 | 題本 B 文字／真聲 |
|---|---:|---:|
| 直查 | 100.0%／84.4% | 100.0%／82.7% |
| 取另一列 | 30.2%／24.1% | 32.3%／26.0% |
| 兩步 | 85.4%／72.7% | 84.9%／68.5% |

靜音以兩個目標同權評分為 50%。真聲辨識 384/384。170/192 同時達舊辨識的嚴格門檻。反向題沒有通過文字門檻，詳 v190。兩步表現有行序捷徑，詳 v191。

* 原本三運算的跨題本交互作用 r=.968 [.958,.976]，兩套題本內直查與反向的類內相關分別 −.878、−.879。三運算共有 350/1,440 同類配對達交叉，物種內打亂另一題本來源平均 70.6，2,000 次上界 p=.00050。只看通過文字的兩運算，交互作用 r=.948 [.930,.962] 仍正，高信心辨識子集 r=.944，但 0/1,440 配對達跨題本的雙向差距，子集亦 0/1,148。這是運算之間差值的可重測性，距離找出各自擅長的錄音仍有一層。直接和兩步的類內相關 .889、.877。
* 在 folds 1–4 的題本 A 擬合，fold 5 題本 B 評估。118 開發來源、74 留出來源。只看通過文字的兩種運算，同類均值、聲學與辨識、再加八維入口 PCA 的 RMSE 分別 .519、.417、.423 logits。去掉兩種主效應後的同類排序分別 50.0%、68.1%、65.7%。全部運算結果另列。入口表示基線這個設定下沒有誤差增益，不能外推到其他層和特徵。PCA 與 ridge 在每個內層訓練折分開估計。錄音在本版前已用過。
* 強反向失敗把三運算交叉結果放大。v190 檢驗能否取另一事件及能否使用它，v191 以行序獨立題本測直接與兩步差距。

補充命令為 `OPENBLAS_NUM_THREADS=1 python3 compare_null.py`。[完整結果](summary.json)、[文字門檻後的結果](restricted.json)、[交叉置換](crossing_null.json)、[預測](prediction.json)，[逐來源](recordings.json)，真聲原始紀錄分成 [GPU 0](omni0/) 和 [GPU 1](omni1/)。
