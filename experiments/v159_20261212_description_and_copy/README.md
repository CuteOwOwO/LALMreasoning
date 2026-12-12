# v159 描述分不開的聲音，還能配回原檔嗎

父版 v153/v155/v158。使用者希望把「講不出來就分不出來」放在第一關。本版先凍結材料、描述問句與原檔題。主要比較 20 組互不重疊的 Speech Commands 真人說話者對。每組有同人不同詞、不同人同詞、同人同詞不同 take 三個條件。兩條件的共同詞、共同說話者與選項位置交換。男女與錄音 session 在資料裡沒有用於控制，因此不同人可能有明顯聲線差異。另取 v158 留出中的合成 12 對（輪廓與音色各半）、同類自然聲 12 對，保留舊刺激作為重測。真人音訊做固定 PCM 去平均、能量裁邊與 RMS 正規化。以未正規化的另一個 take 當干擾項的做法不適用於這裡，所有真人原檔均經同一流程。來源及新檔各自記錄 SHA。

測量三段原檔二選一與兩段同檔判斷。每對的兩個目標都測，交換參考順序，兩段題平衡 A/Yes 與 A/No。三段再測 target gain 降低的版本。自由描述單段提問，每段由兩種問法產生簡短開放描述，不提示兩段的差異或後續題目。下游 v160 將用另一問法對同一錄音產生的描述當目標，測僅看文字的盲配對能力，另做同文字複本控制。字串相同率也會報告，單靠字串不同不算具有可重複的區別。核心判準是同一材料家族中，若跨問法文字描述仍低但原音穩定配對成功，便有操作性反例。若兩者同低，仍可能共同受感知難度或題型所限。比較聲音關係時以說話者對作為獨立單位。

下載 Speech Commands v0.02 官方公開封存，來源網址與批次原檔逐一寫入題本。執行用 v153 的原生 scorer 與凍結 Qwen2.5-Omni-3B。資料準備、分析與正式執行命令將附在結果。狀態待執行。

## 執行中追加平行推論

v161 完成後，用 RLG00 GPU1 接手同一凍結題本的第 26–43 號區塊。沿用 v153 scorer 的前處理、生成與選項計分，只複製 runner 後加區塊切分與獨立 runtime 檔名。原 worker 在補分前驗證已存在的輸出並跳過。沒有重寫已完成區塊。

尾段完畢後，同一張空卡接手區塊 20–25。命令同補分 runner，入口換成 `score_middle.py`。

## 完成結果

設計與主提問於 12 月 12 日凍結，推論跨午夜完成。RLG00 GPU0 主 worker 記錄 918.8 秒，GPU1 第 26–43 號區塊記錄 254.3 秒，後續協助 20–25 號區塊，實際從 21 開始，兩個 worker 在共享目錄依已存在區塊跳過。GPU1 小段記錄 72.8 秒，三個 runtime 均記錄各自模型、腳本與資源。最後輸出 44 區塊、1,344 筆選擇題、296 則自由描述，同一材料不重複當獨立樣本。查核 40 個獨立說話者、100 個新剪輯的來源雜湊、16k 單聲道一秒、複本雜湊及正確位置。每組真人條件共享同一 anchor，其餘錄音為三種關係的干擾聲，均交叉參考位置及查詢目標。語料來源未標配同性別或 session；自然非語音組與合成組沿用 v158 題，不是新錄音的獨立複驗。

```sh
python3 experiments/v159_20261212_description_and_copy/prepare.py /mnt/local/i_Angus/lalm_reasoning/speech_commands/v0.02.tar.gz
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v153_20261212_unfamiliar_sound_matching/score.py experiments/v159_20261212_description_and_copy omni
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v159_20261212_description_and_copy/score_tail.py experiments/v159_20261212_description_and_copy omni
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v159_20261212_description_and_copy/score_middle.py experiments/v159_20261212_description_and_copy omni
```

| 真人語音參考關係 | 三段原檔配對首選 | 配對排序 | 目標降音量首選 |
|---|---:|---:|---:|
| 同人不同詞 | 80/80（100.0%） | 100.0% | 79/80（98.8%） |
| 不同人同詞 | 42/80（52.5%） | 88.8% | 41/80（51.2%） |
| 同人同詞不同 take | 40/80（50.0%） | 62.5% | 40/80（50.0%） |

同事件不同自然錄音的三段配對為 44/48，合成聲為 24/48。本批加入 Yes/No 的字母映射反轉。兩段題 A=Yes 到 A=No 時，同人不同詞首選從 100% 降至 50%，配對排序仍為 100%。同人同詞的兩題映射均 50%，平均 A/B log-odds 分別 +1.086 和 +1.034，顯示 A 標籤的偏好在映射反轉後仍存在。映射改同時改語意次序，有可能同時牽涉回答格式。原音與文字診斷的逐對統計見 v160。
