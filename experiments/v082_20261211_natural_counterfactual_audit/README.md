# v082 — 自然輸入交換與 FP32 複核

- 日期／父版：2026-12-11，v081。
- 狀態：完成；設計在v081全量結果分析前固定。[結果](RESULTS.md)
- 問題：v081 的規則差異是否依賴真實輸入類別？辨識匹配與翻轉在 FP32 decoder 是否仍成立？

v081 保留自然輸入並匹配原生辨識，但每個類別使用自己的候選表。題幹偏愛某個事件可能造成高分；本版對同一題真的換入第二事件，與正反分配組成四格。這是自然輸入的 counterfactual control，不修改權重或 latent。

## 事前判準

使用 v081 所有 fold5 的200組三路，對每組固定 query bank = 該組類別 c，另一類 c' = v081 候選表第二類，同一 fold、同一排序序號的自然輸入。共有600個 query-route 組、每個組測兩種輸入，共1200個自然輸入／題組組合。沒有按 v081 推理結果選案例。模型 revision、媒體與 prompt 全沿用 v081；本版只是固定題幹後交換真實輸入，decoder/LM head 轉 FP32，音訊塔及原生入口 embedding 保留 BF16 的同一數值。先擷取所有原生 prefix，再升 decoder 精度，與 v080 相同。

每題組四個程式，測兩事件×兩個分配，報四格全對與互動量 D=四格正解 logit margin 平均。若回答不隨輸入改變，四格不可能全部正確；只隨姓名或題幹改變的加性偏差在 D 中抵消。D 的正值仍不單獨證明完整語意推理。

格式控制：每個題組兩事件、各兩種純文字描述，正反分配；各程式至少90%正確才採用。與 v081 的文字格式門檻取交集。交換後辨識 gold 按實際事件重算：在原題的四候選中，c 在索引0、c'在索引1，反序題相應校正；不把換入的另一物種當錯誤。

主要核驗：對 v081 已由辨識選出的同錄音跨路嚴配，在 FP32 重算原輸入的辨識匹配、自由命名與同一道原題的翻轉。不再依推理挑配對。另報兩邊事件都通過辨識時的四格表現。強翻轉沿用雙邊 |margin|>.25；不過嚴配則記失敗、不沿用 BF16 標籤。新名字／新題型不在本輪範圍，這是數值與輸入依賴的複核。

所有200組、每路1200種輸入組合都保存，不能只報有利模態。各 query 配對會重用原始來源，report 必須記來源連通群聚大小；連通群聚太少時不作可靠的抽樣顯著性主張。這是既有資料的診斷，不是獨立benchmark。

## 方法與來源

模型、caption/TTS、hash、seed811211沿用 v081。大型 prefix 僅暫存 CPU 記憶體，不改媒體。新程式 `measure.py` 只向本版寫出，原版所有檔案只讀。每次載入前檢查 GPU 空閒。本版不訓練預測器，目的是檢查 v081 的現象是否可解讀。

## 精確命令／結果／限制

執行前原文：命令與狀態於實際執行後追加；完整結果見未來的 `summary.json`。FP32 decoder 也不等於 FP32 音訊塔，本版固定 encoder 輸出數值，只排除 decoder 計算精度的解釋。四格能排除不看輸入的題幹先驗，但不能保證模型提取的所有音訊細節等價。完成數字已追加在下節。

## 2026-12-11 完成紀錄

600組固定題幹／路徑、1200種輸入／題組組合全部完成。四格準確率真聲83.40%、文字100%、TTS96.48%；四格全對率35.16%、100%、86.20%。採用v081開發程式以外的兩組名字／措辭，按文字控制逐程式過門。即使換入另一事件，文字仍全部答對，因此原文字滿分不只是永遠偏向題幹第一個事件。

v081辨識預選跨路配對，FP32下仍嚴配：真聲／文字34對、真聲／TTS43對、文字／TTS79對；強翻轉分別7、4、2。來源交換構成一個大的共享來源連通群，因此這輪不以600組做獨立樣本bootstrap顯著性推論。

原controller預定使用RLG99的GPU3/2/0；啟動前檢查發現GPU3/2已被其他使用者的minizero工作佔用，兩分片在載入模型前被idle assertion擋下。保留 `run0.log`、`run1.log` 及初始failed controller狀態；沒有停其他工作。分片2正常在RLG99 GPU0執行。另只讀核對RLG00兩卡空閒、torch2.8.0+cu128／transformers4.57.1相同，將v081媒體以rsync --ignore-existing複製到同一路徑，並核對三份模型權重SHA-256全部相同；分片0/1改在RLG00 GPU0/1。原始媒體不覆寫。Runtime逐分片記實際host與GPU，另有v081/remote_weight_verification.json。所有模型工作已自然結束，GPU已釋放。

精確已執行命令如下；遠端兩條分別透過foreground SSH執行，無需background shell保持存活：

```sh
# RLG99，同本版目錄
PY=/home/i_Angus/angus_MAI/.venv-research/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u controller.py
# 原controller實際成功的命令
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u measure.py --shard 2
# RLG00，同本版共享NFS目錄
PY_REMOTE=/mnt/local/i_Angus/mai-latent-venv/bin/python
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY_REMOTE" -u measure.py --shard 0
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY_REMOTE" -u measure.py --shard 1
# 三分片complete後重啟controller：全數跳過推論，只分析並記complete。
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u controller.py
```

最後一條沒有重跑或覆寫模型原始輸出。較嚴格辨識caliper與姓名質量分析獨立登記在v083，不能用來替換本版事前條件。下一步應先處理文字100%天花板與同模態缺少強翻轉，再討論新的幾何好用區域。

另已執行 `OPENBLAS_NUM_THREADS=1 "$PY" audit.py`：600筆／1200組合、每筆實際類別與query類別、反事實來源、精確問題集合、有限值及FP32 dtype均通過；跨主機重複的全部文字控制logits最大差為0，所有決策相同。見audit.json。
