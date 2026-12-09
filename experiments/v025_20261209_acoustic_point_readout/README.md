# v025 一個點能否透露片段的聲學特徵？

日期 2026-12-09，父版本 v024。事前判準。v024 的九選一動物名稱不足以描述同類不同錄音。本輪只測兩個可獨立從波形核對的屬性：檔案時長（包含靜音），以及 16kHz mono 波形的 Welch 功率譜累積達 50% 的頻率（Hz，並非基頻）。後者 Hann window 512 samples、50% overlap、去區塊均值。資料使用 v006 自然叫聲 train 216、validation 54 與 v024 的新自然錄音；不將文字、TTS 或合成反例納入訓練或評分。

在原 L31 anchor 上做帶截距的二輸出線性 ridge，取兩目標 log2 值。先用訓練集中心與向量 RMS norm 縮放，alpha 固定 .1，不選模型。新點讀取僅需自身 4096 個數及凍結權重。報新集兩個目標的中位絕對誤差（s、Hz）、Spearman，和容許正解動物名的強基線（各訓練類別的目標中位數）。主判準是按新錄音配對，比較絕對 log2 誤差平均值，點讀取須比類別基線低才能說觀察到超過類別的資訊；分項解讀。以 validation 的絕對 log2 殘差第 ceil(.8*(n+1)) 小值建單一對稱區間，實測新錄音覆蓋率，不能保證任意點。無聲或頻譜無有效能量則列為不可評分。原始波形只用於建立訓練標註與評分。不推估主觀情緒、事件次數或完整逐字描述。

## 結果與限制

完成 216/54/173 段 train/validation/新增測試，無跳過。兩個目標的測試 log2 絕對誤差平均均比已知動物類別的基線小。時長為 .169 對 .608，頻譜中位頻率為 .714 對 .735，後者改善很小。時長排名相關 .852，秒數中位絕對誤差 .271 s；類別基線在秒數的中位絕對誤差反而較低（.083 s），與 173 例中 108 例時長四捨五入為 5.00 秒的集中分布相容。索引位置、音訊 token 長度都可能透露時長。頻譜排名相關 .634，中位絕對誤差 296.5 Hz（基線 312.5 Hz），不適合精確描述音高。以 validation 建立的名目 80% 區間，在新資料實際覆蓋時長 80.9%、頻譜 63.6%，後者明顯不足。此處只描述資料內表現，未建立兩方法差異的統計顯著性。

第一個未用於擬合的點 new_0 的解碼為 dog、sound、4.83 秒與約 835 Hz 頻譜中點；錄音 metadata 為 dog、波形實際 5.00 秒、約 594 Hz。輸出沒有讀取該錄音的音波或近鄰。測量需用提供的同一模型／層／前綴所產生的 4096 維點；聲學頭的驗證範圍限於自然動物聲。新類別、合成任意座標或多事件描述還需要不同標註與拒答測試。下一步要排除片長線索後檢驗局部可核實事件，例如叫了幾次。

CPU 確定性 ridge，沒有在本版使用 GPU。來源模型 revision、輸入波形與向量 hash 繼承 v024 runtime 與 v006 索引，讀入時逐檔核對。Python 及環境沿用 research venv。[程式與單點使用入口](acoustics.py) · [逐例屬性與真值](outcomes.jsonl) · [結果與權重 hash](summary.json)

```sh
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/i_Angus/angus_MAI/.venv-research/bin/python acoustics.py --fit
env OPENBLAS_NUM_THREADS=2 /home/i_Angus/angus_MAI/.venv-research/bin/python acoustics.py --point ../v024_20261209_audio_point_description/points/new_0.npy
```
